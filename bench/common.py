#!/usr/bin/env python3
"""Shared plumbing for the Qwen4-35B-A3B vLLM benchmarks (stdlib only).

Endpoint/model come from the environment:
  BASE   root URL of the OpenAI-compatible server (default http://127.0.0.1:8030)
  MODEL  served model name (default muse-glimmer-1.5-30b)

Method rules baked in here:
  * every measured request starts with a unique nonce (nonce()) so the prefix
    cache cannot serve it; warm-extension requests reuse the same prefix;
  * generated lengths are forced with min_tokens == max_tokens and ignore_eos,
    so early EOS cannot fake a throughput difference;
  * TTFT = first content OR reasoning token chunk - request sent (client side);
  * never mix aggregate tok/s (batch wall) with single-stream decode tok/s.

No network happens at import time, so --help works with the server down.
"""
import http.client
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime

BASE = os.environ.get("BASE", "http://127.0.0.1:8030").rstrip("/")
MODEL = os.environ.get("MODEL", "muse-glimmer-1.5-30b")

GREEDY = {"temperature": 0.0, "presence_penalty": 0.0}
SAMPLED = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
NVIDIA_QUERY = ("index,name,power.limit,power.draw,clocks.sm,clocks.mem,"
                "memory.total,memory.used,temperature.gpu,utilization.gpu")


# ---------------------------------------------------------------- HTTP basics
def _split_base(base=None):
    u = urllib.parse.urlsplit(base or BASE)
    scheme = u.scheme or "http"
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if scheme == "https" else 80)
    return scheme, host, port, (u.path.rstrip("/") if u.path else "")


def _http_error(url, exc):
    try:
        detail = exc.read().decode("utf-8", "replace")[:2000]
    except Exception:
        detail = ""
    return RuntimeError(f"POST {url} -> HTTP {exc.code}: {detail}")


def post_json(path, payload, timeout=1800, base=None):
    url = (base or BASE) + path
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        raise _http_error(url, exc) from None


def get_json(path, timeout=30, base=None):
    url = (base or BASE) + path
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        raise _http_error(url, exc) from None


def get_text(path, timeout=30, base=None):
    url = (base or BASE) + path
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def _thinking(body, thinking):
    # Muse Glimmer always thinks (default effort xhigh); "low" is the smallest budget.
    if not thinking:
        body["chat_template_kwargs"] = {"reasoning_effort": "low"}
    return body


def nonce(tag="run"):
    """Unique marker that must go at the very START of a cold prompt."""
    return f"[{tag} {uuid.uuid4().hex[:12]}] "


# ------------------------------------------------------------------ tokenizer
def tokenize(text, add_special_tokens=None, timeout=600, base=None):
    body = {"model": MODEL, "prompt": text}
    if add_special_tokens is not None:
        body["add_special_tokens"] = bool(add_special_tokens)
    r = post_json("/tokenize", body, timeout=timeout, base=base)
    if isinstance(r, list):
        return r
    ids = r.get("tokens")
    return ids if isinstance(ids, list) else []


def count_tokens(text, add_special_tokens=None, timeout=600, base=None):
    body = {"model": MODEL, "prompt": text}
    if add_special_tokens is not None:
        body["add_special_tokens"] = bool(add_special_tokens)
    r = post_json("/tokenize", body, timeout=timeout, base=base)
    if isinstance(r, list):
        return len(r)
    if isinstance(r.get("count"), int):
        return r["count"]
    ids = r.get("tokens")
    return len(ids) if isinstance(ids, list) else 0


_MAX_LEN = None


def max_model_len(base=None):
    """vLLM's /tokenize response carries max_model_len; None when unavailable."""
    global _MAX_LEN
    if _MAX_LEN is not None:
        return _MAX_LEN
    try:
        r = post_json("/tokenize", {"model": MODEL, "prompt": "x"}, timeout=30, base=base)
        val = r.get("max_model_len")
        _MAX_LEN = int(val) if val else None
    except Exception:
        _MAX_LEN = None
    return _MAX_LEN


# --------------------------------------------------------------- SSE timing
def _sse_events(path, body, kind, timeout=3600, base=None):
    """POST an SSE request; return parsed events with a client timestamp each.

    Timestamps are taken when a `data:` line is parsed. A server that coalesces
    several SSE events into one TCP read can show them at the same instant; that
    is inherent to client-side timing and is why chunks are also counted.
    """
    scheme, host, port, prefix = _split_base(base)
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = cls(host, port, timeout=timeout)
    raw_body = json.dumps(body).encode()
    t_sent = time.perf_counter()
    conn.request("POST", prefix + path, raw_body,
                 {"Content-Type": "application/json", "Accept": "text/event-stream",
                  "Connection": "close"})
    resp = conn.getresponse()
    if resp.status != 200:
        detail = resp.read().decode("utf-8", "replace")[:2000]
        conn.close()
        raise RuntimeError(f"POST {path} -> HTTP {resp.status}: {detail}")
    out = []
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        try:
            ev = json.loads(data)
        except Exception:
            continue
        out.append((time.perf_counter(), ev))
    conn.close()
    return t_sent, out


def _accumulate_tool_call(slots, tc):
    idx = tc.get("index")
    if idx is None:
        idx = max(slots) if slots else 0
    slot = slots.setdefault(idx, {"id": "", "type": "function",
                                  "function": {"name": "", "arguments": ""}})
    if tc.get("id"):
        slot["id"] = slot["id"] or tc["id"]
    if tc.get("type"):
        slot["type"] = tc["type"]
    fn = tc.get("function") or {}
    if fn.get("name"):
        slot["function"]["name"] += fn["name"]
    if fn.get("arguments"):
        slot["function"]["arguments"] += fn["arguments"]


def _finish_stream(kind, t_sent, events, text_parts, reasoning_parts, tool_slots,
                   usage, finish_reason, t_tool_first):
    chunks = []
    t_first = t_content = t_reason = None
    for t, ev in events:
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if kind == "chat":
                d = ch.get("delta") or {}
                c = d.get("content") or ""
                r = d.get("reasoning_content") or d.get("reasoning") or ""
            else:
                c = ch.get("text") or ""
                r = ""
            if not c and not r:
                continue
            ids = d.get("token_ids") or ch.get("token_ids")
            n = len(ids) if isinstance(ids, list) and ids else None
            chunks.append({"t": t, "chars": len(c) + len(r), "n": n,
                           "kind": "content" if c else "reasoning"})
            if t_first is None:
                t_first = t
            if c and t_content is None:
                t_content = t
            if r and t_reason is None:
                t_reason = t
    wall = time.perf_counter() - t_sent
    n_out = int((usage or {}).get("completion_tokens") or 0)
    if not n_out:
        n_out = sum((e.get("n") or 1) for e in chunks)
    t_last = chunks[-1]["t"] if chunks else None
    ttft = (t_first - t_sent) if t_first else None
    decode_tps = None
    if t_first and t_last and n_out > 1 and t_last > t_first:
        decode_tps = (n_out - 1) / (t_last - t_first)
    return {
        "ttft_s": ttft,
        "ttft_content_s": (t_content - t_sent) if t_content else None,
        "ttft_reasoning_s": (t_reason - t_sent) if t_reason else None,
        "t_first_tool_s": (t_tool_first - t_sent) if t_tool_first else None,
        "wall_s": wall,
        "n_output_tokens": n_out,
        "n_chunks": len(chunks),
        "decode_tok_s": decode_tps,
        "finish_reason": finish_reason,
        "usage": usage or {},
        "text": "".join(text_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_slots[k] for k in sorted(tool_slots)],
        "chunks": chunks,
    }


def stream_chat(messages, max_tokens=256, min_tokens=None, ignore_eos=True,
                temperature=0.0, top_p=None, top_k=None, presence_penalty=None,
                thinking=False, tools=None, tool_choice=None, extra=None,
                timeout=3600, base=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True},
            "ignore_eos": bool(ignore_eos), "temperature": temperature}
    if min_tokens is not None:
        body["min_tokens"] = min_tokens
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if presence_penalty is not None:
        body["presence_penalty"] = presence_penalty
    if tools is not None:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"
    _thinking(body, thinking)
    if extra:
        body.update(extra)
    t_sent, events = _sse_events("/v1/chat/completions", body, "chat", timeout=timeout, base=base)
    text_parts, reasoning_parts, tool_slots = [], [], {}
    usage, finish, t_tool_first = None, None, None
    for t, ev in events:
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            d = ch.get("delta") or {}
            c = d.get("content") or ""
            r = d.get("reasoning_content") or d.get("reasoning") or ""
            if c:
                text_parts.append(c)
            if r:
                reasoning_parts.append(r)
            for tc in d.get("tool_calls") or []:
                if t_tool_first is None:
                    t_tool_first = t
                _accumulate_tool_call(tool_slots, tc)
    return _finish_stream("chat", t_sent, events, text_parts, reasoning_parts,
                          tool_slots, usage, finish, t_tool_first)


def stream_completions(prompt, max_tokens=256, min_tokens=None, ignore_eos=True,
                       temperature=0.0, top_p=None, top_k=None, presence_penalty=None,
                       extra=None, timeout=3600, base=None):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True},
            "ignore_eos": bool(ignore_eos), "temperature": temperature}
    if min_tokens is not None:
        body["min_tokens"] = min_tokens
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if presence_penalty is not None:
        body["presence_penalty"] = presence_penalty
    if extra:
        body.update(extra)
    t_sent, events = _sse_events("/v1/completions", body, "completion",
                                 timeout=timeout, base=base)
    text_parts, usage, finish = [], None, None
    for t, ev in events:
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            if ch.get("text"):
                text_parts.append(ch["text"])
    return _finish_stream("completion", t_sent, events, text_parts, [], {},
                          usage, finish, None)


def chat_once(messages, max_tokens=512, temperature=0.0, thinking=False,
              tools=None, tool_choice=None, logprobs=False, top_logprobs=None,
              extra=None, timeout=1800, base=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature}
    if tools is not None:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"
    if logprobs:
        body["logprobs"] = True
        if top_logprobs is not None:
            body["top_logprobs"] = top_logprobs
    _thinking(body, thinking)
    if extra:
        body.update(extra)
    r = post_json("/v1/chat/completions", body, timeout=timeout, base=base)
    choice = (r.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {
        "text": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason"),
        "logprobs": (choice.get("logprobs") or {}).get("content"),
        "usage": r.get("usage") or {},
    }


def completions_once(prompt, max_tokens=1, temperature=0.0, extra=None,
                     timeout=1800, base=None):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens,
            "temperature": temperature}
    if extra:
        body.update(extra)
    return post_json("/v1/completions", body, timeout=timeout, base=base)


# ------------------------------------------------------------------- metrics
_SAMPLE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)$")
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_metrics(text):
    series = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE_RE.match(line)
        if not m:
            continue
        name, labels_raw, val_raw = m.groups()
        try:
            val = float(val_raw)
        except ValueError:
            continue
        if math.isnan(val) or math.isinf(val):
            continue
        labels = tuple(sorted((k, v.replace('\\"', '"')) for k, v in
                              _LABEL_RE.findall(labels_raw or "")))
        series[(name, labels)] = series.get((name, labels), 0.0) + val
    return series


class Metrics:
    def __init__(self, series):
        self.series = series

    @property
    def names(self):
        return {name for name, _ in self.series}


class MetricsDelta:
    def __init__(self, before, after):
        self.before, self.after = before, after

    def _names(self, needles, exclude):
        names = self.before.names | self.after.names
        low = [n.lower() for n in needles]
        ex = [x.lower() for x in exclude]
        return {n for n in names
                if all(x in n.lower() for x in low)
                and not any(x in n.lower() for x in ex)}

    def total(self, *needles, exclude=()):
        names = self._names(needles, exclude)
        s = 0.0
        for (name, _), v in self.after.series.items():
            if name in names:
                s += v
        for (name, _), v in self.before.series.items():
            if name in names:
                s -= v
        return s

    def by_label(self, label, *needles, exclude=()):
        names = self._names(needles, exclude)
        out = {}
        for snap, sign in ((self.after, 1.0), (self.before, -1.0)):
            for (name, labels), v in snap.series.items():
                if name not in names:
                    continue
                d = dict(labels)
                key = d.get(label, "")
                out[key] = out.get(key, 0.0) + sign * v
        return out

    def prefix_cache(self):
        return {"queries": self.total("prefix_cache_queries"),
                "hits": self.total("prefix_cache_hits")}

    def spec_decode(self):
        drafts = self.total("spec_decode_num_drafts")
        draft_tokens = self.total("spec_decode_num_draft_tokens")
        accepted = self.total("spec_decode_num_accepted_tokens", exclude=("per_pos",))
        per_pos = self.by_label("position", "spec_decode_num_accepted_tokens_per_pos")
        positions = []
        for key in per_pos:
            try:
                positions.append((int(key), key))
            except (TypeError, ValueError):
                positions.append((10 ** 9, key))
        rates = {k: (per_pos[k] / drafts if drafts else None)
                 for _, k in sorted(positions)}
        return {
            "drafts": drafts,
            "draft_tokens": draft_tokens,
            "accepted_tokens": accepted,
            "mean_acceptance_length": (1.0 + accepted / drafts) if drafts else None,
            "accept_rate": (accepted / draft_tokens) if draft_tokens else None,
            "accepted_per_pos": {k: per_pos[k] for _, k in sorted(positions)},
            "per_pos_accept_rate": rates,
            "enabled": bool(drafts),
        }

    def tokens(self):
        prompt = self.total("prompt_tokens_total")
        generation = self.total("generation_tokens_total")
        if prompt == 0:
            prompt = self.total("prompt_tokens", exclude=("prefix", "spec"))
        if generation == 0:
            generation = self.total("generation_tokens", exclude=("spec",))
        return {"prompt": prompt, "generation": generation}

    def as_dict(self):
        return {"prefix_cache": self.prefix_cache(),
                "spec_decode": self.spec_decode(),
                "tokens": self.tokens()}


def metrics_snapshot(base=None):
    return Metrics(parse_metrics(get_text("/metrics", timeout=30, base=base)))


def metrics_block(before, after):
    return MetricsDelta(before, after).as_dict()


# -------------------------------------------------------------- chunk timing
def percentile(values, p):
    if not values:
        return None
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return vals[int(k)]
    return vals[lo] * (hi - k) + vals[hi] * (k - lo)


def dist(values):
    if not values:
        return {"count": 0}
    return {"count": len(values),
            "p50": percentile(values, 50), "p90": percentile(values, 90),
            "p99": percentile(values, 99), "min": min(values),
            "max": max(values), "mean": statistics.fmean(values)}


def chunk_stats(result):
    """Chunk-gap distribution plus a tokens-per-chunk estimate.

    vLLM normally emits one SSE chunk per output token; with --stream-interval
    or a spec-decode burst parser several tokens can share a chunk. Exact
    per-chunk token counts are used when the server sends delta.token_ids;
    otherwise tokens are apportioned by text share (flagged below).
    """
    chunks = result.get("chunks") or []
    if len(chunks) < 2:
        return {"n_chunks": len(chunks), "exact_chunk_tokens": False}
    gaps_ms = [(chunks[i]["t"] - chunks[i - 1]["t"]) * 1000.0
               for i in range(1, len(chunks))]
    n_out = result.get("n_output_tokens") or len(chunks)
    exact = all(c.get("n") for c in chunks)
    total_chars = sum(c["chars"] for c in chunks) or 1
    if not exact and n_out == len(chunks):
        # one token per SSE chunk: exact by construction
        per_chunk = [1] * len(chunks)
        exact = True
    else:
        per_chunk = []
        for c in chunks:
            if c.get("n"):
                per_chunk.append(c["n"])
            else:
                per_chunk.append(max(1, round(n_out * c["chars"] / total_chars)))
    per_token_ms = [g / max(1, per_chunk[i + 1]) for i, g in enumerate(gaps_ms)]
    return {
        "n_chunks": len(chunks),
        "exact_chunk_tokens": exact,
        "inter_chunk_ms": dist(gaps_ms),
        "per_token_ms": dist(per_token_ms),
        "tokens_per_chunk": dist(per_chunk),
    }


def strip_chunks(result):
    result.pop("chunks", None)
    return result


def stats_summary(rows, keys):
    """median/min/max of selected numeric keys across repeated runs."""
    out = {}
    for key in keys:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        if vals:
            out[key] = {"median": statistics.median(vals), "min": min(vals),
                        "max": max(vals), "n": len(vals)}
    return out


# ----------------------------------------------------------- synthetic haystack
_WORDS = ["cache", "index", "queue", "router", "ledger", "parser", "buffer",
          "token", "session", "frame", "layout", "wire", "store", "metric",
          "shard", "cursor", "policy", "schema", "worker", "sink", "source",
          "digest", "mount", "probe", "scheduler", "registry", "codec",
          "filter", "stream", "binder", "planner", "handle", "region", "vault"]
_CLASSES = ["Session", "Frame", "Token", "Index", "Router", "Ledger", "Buffer",
            "Cursor", "Policy", "Shard", "Worker", "Registry", "Codec",
            "Planner", "Handle", "Region", "Vault", "Scheduler"]
_PKGS = ["core", "runtime", "storage", "net", "util", "api", "sync", "io"]


def _camel(word):
    return "".join(p.capitalize() for p in word.split("_"))


def _synth_block(rng):
    kind = rng.random()
    w1, w2 = rng.choice(_WORDS), rng.choice(_WORDS)
    if w1 == w2:
        w2 = rng.choice(_WORDS)
    cls = rng.choice(_CLASSES)
    if kind < 0.18:
        return (f"@dataclass(frozen=True)\n"
                f"class {cls}Config:\n"
                f'    """Configuration for :class:`{cls}`."""\n\n'
                f"    name: str\n"
                f"    capacity: int = {rng.choice([32, 64, 128, 256, 512])}\n"
                f"    retries: int = {rng.choice([2, 3, 4, 5])}\n"
                f"    tags: Tuple[str, ...] = field(default_factory=tuple)\n")
    if kind < 0.36:
        return (f"def normalize_{w1}(value: str) -> str:\n"
                f'    """Normalize a {w1} name used by the {w2} layer."""\n'
                f"    text = value.strip().lower()\n"
                f"    if not text:\n"
                f'        raise ValueError("value must not be empty")\n'
                f'    return "_".join(part for part in text.replace("-", " ").split() if part)\n')
    if kind < 0.52:
        return (f"def parse_{w1}(payload: Mapping[str, Any]) -> {cls}Config:\n"
                f'    """Build a {cls}Config from a decoded JSON object."""\n'
                f'    name = normalize_{w1}(str(payload.get("name", "{w1}")))\n'
                f'    capacity = int(payload.get("capacity", {rng.choice([64, 128, 256])}))\n'
                f"    if capacity <= 0:\n"
                f'        raise ValueError(f"capacity must be positive, got {{capacity}}")\n'
                f"    return {cls}Config(name=name, capacity=capacity,\n"
                f'                        tags=tuple(payload.get("tags", ())))\n')
    if kind < 0.72:
        return (f"class {cls}:\n"
                f'    """Bounded {w1} container used by the {w2} path."""\n\n'
                f"    def __init__(self, limit: int = RETRY_LIMIT) -> None:\n"
                f"        self.limit = limit\n"
                f"        self._items: Dict[str, Any] = {{}}\n"
                f"        self._order: List[str] = []\n\n"
                f"    def add(self, key: str, value: Any) -> None:\n"
                f'        """Insert `value` under `key`, evicting the oldest entry."""\n'
                f"        if key in self._items:\n"
                f"            self._order.remove(key)\n"
                f"        self._items[key] = value\n"
                f"        self._order.append(key)\n"
                f"        while len(self._order) > self.limit:\n"
                f"            self._items.pop(self._order.pop(0), None)\n\n"
                f"    def get(self, key: str, default: Any = None) -> Any:\n"
                f'        """Return the value for `key` or `default`."""\n'
                f"        return self._items.get(key, default)\n\n"
                f"    def stats(self) -> Dict[str, int]:\n"
                f"        return {{\"size\": len(self._items), \"limit\": self.limit}}\n")
    if kind < 0.86:
        n = rng.choice([3, 4, 5, 7, 11])
        lines = [f"def {w1}_{w2}_table(n: int = {n}) -> List[int]:",
                 f'    """Precompute a small {w1}/{w2} lookup table."""',
                 "    table = [0] * n",
                 "    for i in range(1, n):",
                 f"        table[i] = (table[i - 1] + {rng.randint(1, 9)}) % {rng.choice([97, 127, 251])}",
                 "    return table", ""]
        return "\n".join(lines)
    return (f"# {w1.title()} tuning constants (measured on the reference node).\n"
            f"{w1.upper()}_TIMEOUT_S = {rng.choice([1.5, 2.0, 4.5, 7.5, 12.5])}\n"
            f"{w1.upper()}_RETRIES = {rng.choice([2, 3, 4, 5])}\n"
            f"{w2.upper()}_WINDOW = {rng.choice([16, 32, 64, 128])}\n")


def _synth_file(rng, path, blocks=14):
    head = (f'"""Synthetic module {path}.\n\n'
            f"Deterministic benchmark input; not part of the real project.\n"
            f'"""\n'
            f"from __future__ import annotations\n\n"
            f"import collections\nimport dataclasses\nimport hashlib\nimport logging\n"
            f"import os\nimport threading\nimport time\n"
            f"from dataclasses import dataclass, field\n"
            f"from typing import Any, Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple\n\n"
            f'LOG = logging.getLogger(__name__)\n\n'
            f"RETRY_LIMIT = {rng.randint(2, 8)}\n"
            f"DEFAULT_TIMEOUT_S = {rng.choice([1.5, 2.5, 5.0, 10.0])}\n")
    parts = [head]
    for _ in range(blocks):
        parts.append(_synth_block(rng))
    return "\n".join(parts)


def synth_repo(seed=0, min_bytes=400_000, max_files=4000):
    """Deterministic dict path -> Python source, at least min_bytes total."""
    files, total, idx = {}, 0, 0
    while (total < min_bytes or idx < 3) and idx < max_files:
        pkg = _PKGS[idx % len(_PKGS)]
        word = _WORDS[(idx * 7 + 3) % len(_WORDS)]
        path = f"{pkg}/{word}_{idx:03d}.py"
        rng = random.Random(seed * 1000003 + idx)
        text = _synth_file(rng, path)
        files[path] = text
        total += len(text)
        idx += 1
    return files


def repo_corpus(seed=0, min_bytes=400_000):
    files = synth_repo(seed=seed, min_bytes=min_bytes)
    chunks = []
    for path in sorted(files):
        chunks.append(f"\n\n# ==================== file: {path} ====================\n")
        chunks.append(files[path])
    return "".join(chunks)


_CORPUS_CACHE = {}


def fit_text(target_tokens, prefix="", suffix="", seed=0, tol=0.005,
             corpus=None, min_bytes=None):
    """Binary-search a slice of the seeded repo corpus to hit target_tokens.

    Returns {"text", "tokens", "target", "error_frac", "cut_chars"}; the whole
    text (prefix + slice + suffix) is measured with the server's /tokenize.
    Tolerance is 0.5% by default.
    """
    target = int(target_tokens)
    key = (seed, target)
    if corpus is None:
        need = min_bytes or max(300_000, target * 6)
        corpus = _CORPUS_CACHE.get(key)
        if corpus is None or len(corpus) < need:
            corpus = repo_corpus(seed=seed, min_bytes=need)
            _CORPUS_CACHE[key] = corpus
    for _ in range(4):
        if count_tokens(prefix + corpus + suffix) >= target:
            break
        corpus = repo_corpus(seed=seed, min_bytes=max(len(corpus) * 2, target * 10))
        _CORPUS_CACHE[key] = corpus
    lo, hi = 0, len(corpus)
    best = None
    for _ in range(28):
        mid = (lo + hi) // 2
        text = prefix + corpus[:mid] + suffix
        n = count_tokens(text)
        err = abs(n - target) / float(target or 1)
        if best is None or err < best[0]:
            best = (err, text, n, mid)
        if err <= tol:
            return {"text": text, "tokens": n, "target": target,
                    "error_frac": err, "cut_chars": mid}
        if n < target:
            lo = mid + 1
        else:
            hi = mid - 1
        if lo > hi:
            break
    err, text, n, mid = best
    return {"text": text, "tokens": n, "target": target,
            "error_frac": err, "cut_chars": mid}


# --------------------------------------------------------------- environment
def _num(s):
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return None


def nvidia_smi(timeout=8):
    try:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={NVIDIA_QUERY}",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return []
    if p.returncode != 0:
        return []
    keys = [k.strip().replace(".", "_") for k in NVIDIA_QUERY.split(",")]
    rows = []
    for line in p.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < len(keys):
            continue
        row = {}
        for k, v in zip(keys, parts):
            row[k] = v if k == "name" else (None if v in ("[N/A]", "N/A", "") else _num(v))
        rows.append(row)
    return rows


def gpu_memory():
    out = []
    for g in nvidia_smi():
        out.append({"index": g.get("index"), "name": g.get("name"),
                    "memory_used_mib": g.get("memory_used"),
                    "memory_total_mib": g.get("memory_total")})
    return out


def host_memory():
    vals = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                vals[k] = int(v.split()[0])
    except OSError:
        return {}
    total = vals.get("MemTotal", 0)
    avail = vals.get("MemAvailable", 0)
    return {"total_mib": total // 1024, "available_mib": avail // 1024,
            "used_mib": (total - avail) // 1024}


def server_models(base=None):
    try:
        return get_json("/v1/models", timeout=5, base=base)
    except Exception as exc:
        return {"error": repr(exc)[:300]}


def env_snapshot(base=None):
    return {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "base": base or BASE,
        "model": MODEL,
        "python": sys.version.split()[0],
        "gpus": nvidia_smi(),
        "host_memory": host_memory(),
        "server_models": server_models(base=base),
    }


def _plain_args(args):
    if args is None:
        return None
    if isinstance(args, dict):
        return args
    if hasattr(args, "__dict__"):
        return {k: v for k, v in vars(args).items() if not k.startswith("_")}
    return args


def write_result(path, payload, args=None):
    """Write a result JSON with an embedded environment/args snapshot."""
    doc = dict(payload)
    meta = env_snapshot()
    meta["args"] = _plain_args(args)
    doc["meta"] = meta
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    return path


def _main():
    import argparse
    ap = argparse.ArgumentParser(description="Shared helpers; import from the bench scripts.")
    ap.add_argument("--selftest", action="store_true",
                    help="print config and tokenize a probe string")
    args = ap.parse_args()
    print(json.dumps({"base": BASE, "model": MODEL}))
    if args.selftest:
        print("tokenize('hello world') =", count_tokens("hello world"))


if __name__ == "__main__":
    _main()
