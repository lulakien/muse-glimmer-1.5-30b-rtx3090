#!/usr/bin/env python3
"""One-row-per-metric markdown summary of a results directory, plus A/B compare.

  summarize.py results/LABEL [--out results/LABEL/summary.md]
  summarize.py compare results/A results/B [--out results/compare_A_B.md]

Reads agent_stream.json, decode_ab.json, toolcall_parity.json, needle.json,
nll.json, greedy_ref_compare.json / greedy_ref_baseline.json and telemetry.csv.
Missing files are skipped. Aggregate tok/s and single-stream decode tok/s use
different denominators and are kept as separate rows on purpose.
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_dir(path):
    """Accept a directory or a bare label under <project>/results."""
    if os.path.isdir(path):
        return path
    results_root = os.environ.get("RESULTS_ROOT", os.path.join(ROOT, "results"))
    alt = os.path.join(results_root, path)
    return alt if os.path.isdir(alt) else path


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def stat(stats, key):
    v = (stats or {}).get(key)
    if isinstance(v, dict):
        return v.get("median")
    return v


def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if abs(v) >= 1000:
            return f"{v:,.1f}"
        if abs(v) >= 100:
            return f"{v:.1f}"
        if abs(v) >= 1:
            return f"{v:.3f}"
        if v == 0:
            return "0"
        return f"{v:.4f}"
    if isinstance(v, (list, dict)):
        return json.dumps(v, separators=(",", ":"))[:120]
    return str(v)


def collect(d):
    """Return an ordered dict metric -> value."""
    rows = {}
    agent = load(os.path.join(d, "agent_stream.json"))
    if agent:
        meta = agent.get("meta") or {}
        rows["meta.model"] = meta.get("model")
        rows["meta.base"] = meta.get("base")
        rows["meta.timestamp"] = meta.get("timestamp")
        for ctx, entry in (agent.get("contexts") or {}).items():
            cold = (entry.get("cold") or {}).get("stats") or {}
            warm = (entry.get("warm") or {}).get("stats") or {}
            p = f"agent.{ctx}"
            rows[f"{p}.cold_ttft_s"] = stat(cold, "ttft_s")
            rows[f"{p}.warm_ttft_s"] = stat(warm, "ttft_s")
            rows[f"{p}.cold_prefill_tok_s"] = stat(cold, "prefill_tok_s")
            rows[f"{p}.warm_prefill_tok_s"] = stat(warm, "prefill_tok_s")
            rows[f"{p}.cold_decode_tok_s"] = stat(cold, "decode_tok_s")
            rows[f"{p}.warm_decode_tok_s"] = stat(warm, "decode_tok_s")
            rows[f"{p}.warm_prefix_hits"] = stat(warm, "prefix_hits")
            rows[f"{p}.warm_uncached_tokens"] = stat(warm, "uncached_tokens")
            rows[f"{p}.warm_accept_len"] = stat(warm, "accept_len")
            rows[f"{p}.warm_inter_chunk_p50_ms"] = stat(warm, "inter_chunk_p50_ms")
            rows[f"{p}.prompt_tokens"] = stat(cold, "prompt_tokens")

    dec = load(os.path.join(d, "decode_ab.json"))
    if dec:
        for key, sec in (dec.get("sections") or {}).items():
            rows[f"decode.{key}.decode_tok_s"] = stat(sec, "decode_tok_s")
            if sec.get("aggregate_tok_s") is not None:
                rows[f"decode.{key}.aggregate_tok_s"] = sec.get("aggregate_tok_s")
            rows[f"decode.{key}.ttft_s"] = stat(sec, "ttft_s")
            rows[f"decode.{key}.accept_len"] = stat(sec, "accept_len")
            rows[f"decode.{key}.forced_ok"] = sec.get("forced_ok")

    tool = load(os.path.join(d, "toolcall_parity.json"))
    if tool:
        rows["toolcall.ok"] = bool(tool.get("ok"))
        for run in tool.get("runs") or []:
            tag = run.get("scenario", "?") + ("_think" if run.get("thinking") else "")
            rows[f"toolcall.{tag}.ok"] = bool(run.get("ok"))

    needle = load(os.path.join(d, "needle.json"))
    if needle:
        for length, entry in (needle.get("lengths") or {}).items():
            runs = entry.get("runs") or []
            ttfts = [r.get("ttft_s") for r in runs if num(r.get("ttft_s")) is not None]
            walls = [r.get("wall_s") for r in runs if num(r.get("wall_s")) is not None]
            rows[f"needle.{length}.recall_k"] = entry.get("recall_best")
            rows[f"needle.{length}.ttft_s"] = (sum(ttfts) / len(ttfts)) if ttfts else None
            rows[f"needle.{length}.total_s"] = (sum(walls) / len(walls)) if walls else None
            rows[f"needle.{length}.prompt_tokens"] = (runs[0].get("prompt_tokens")
                                                      if runs else None)

    nll = load(os.path.join(d, "nll.json"))
    if nll:
        rows["nll.mean_nll"] = nll.get("mean_nll")
        rows["nll.ppl"] = nll.get("ppl")
        rows["nll.tokens"] = nll.get("tokens")
        for name, row in (nll.get("texts") or {}).items():
            rows[f"nll.{name}.nll"] = row.get("nll")

    compare = load(os.path.join(d, "greedy_ref_compare.json"))
    if compare:
        c = compare.get("comparison") or {}
        overall = c.get("overall") or {}
        rows["greedy.exact_match_rate"] = overall.get("exact_match_rate")
        rows["greedy.identical_prompts"] = overall.get("identical_prompts")
        rows["greedy.mean_abs_dlogprob"] = overall.get("mean_abs_dlogprob")
        for pid, row in (c.get("prompts") or {}).items():
            rows[f"greedy.{pid}.identical"] = row.get("identical")
    else:
        base = load(os.path.join(d, "greedy_ref_baseline.json"))
        if base:
            rows["greedy.baseline_prompts"] = len(base.get("prompts") or [])
            rows["greedy.baseline_n"] = base.get("n")

    tele = os.path.join(d, "telemetry.csv")
    if os.path.exists(tele):
        try:
            with open(tele, newline="") as f:
                gpus, host_peak = {}, 0
                for row in csv.DictReader(f):
                    gi = row.get("gpu_index") or "host"
                    g = gpus.setdefault(gi, {"mem": 0, "power": 0, "temp": 0})
                    for key, field in (("mem", "mem_used_mib"), ("power", "power_w"),
                                       ("temp", "temp_c")):
                        try:
                            g[key] = max(g[key], float(row.get(field) or 0))
                        except ValueError:
                            pass
                    try:
                        host_peak = max(host_peak, int(row.get("host_ram_used_mib") or 0))
                    except ValueError:
                        pass
                for gi, g in gpus.items():
                    if gi != "host":
                        rows[f"gpu{gi}.peak_mem_mib"] = g["mem"]
                        rows[f"gpu{gi}.peak_power_w"] = g["power"]
                        rows[f"gpu{gi}.peak_temp_c"] = g["temp"]
                if host_peak:
                    rows["host.peak_ram_mib"] = host_peak
        except OSError:
            pass
    return rows


def render_single(d, rows):
    lines = [f"# Bench summary: {os.path.basename(os.path.normpath(d))}", "",
             f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}", "",
             "Aggregate tok/s (c4 batch wall) and single-stream decode tok/s use different "
             "denominators; do not compare them directly.", "",
             "| metric | value |", "|---|---|"]
    for k, v in rows.items():
        lines.append(f"| `{k}` | {fmt(v)} |")
    if len(lines) <= 8:
        lines.append("| _no result JSONs found_ | — |")
    return "\n".join(lines) + "\n"


def render_compare(da, db, ra, rb):
    keys = list(ra.keys()) + [k for k in rb.keys() if k not in ra]
    lines = [f"# Bench compare: {os.path.basename(os.path.normpath(da))} vs "
             f"{os.path.basename(os.path.normpath(db))}", "",
             "| metric | A | B | B-A |", "|---|---|---|---|"]
    for k in keys:
        a, b = ra.get(k), rb.get(k)
        na, nb = num(a), num(b)
        delta = (nb - na) if (na is not None and nb is not None) else None
        lines.append(f"| `{k}` | {fmt(a)} | {fmt(b)} | "
                     f"{('+' if delta is not None and delta > 0 else '') + fmt(delta) if delta is not None else '—'} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="DIR or: compare DIR_A DIR_B")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.paths[0] == "compare":
        if len(args.paths) != 3:
            raise SystemExit("compare needs exactly two directories")
        da, db = resolve_dir(args.paths[1]), resolve_dir(args.paths[2])
        text = render_compare(da, db, collect(da), collect(db))
    else:
        if len(args.paths) != 1:
            raise SystemExit("expected one results directory (or: compare DIR_A DIR_B)")
        d = resolve_dir(args.paths[0])
        text = render_single(d, collect(d))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
        print("wrote", args.out)
    print(text, end="")


if __name__ == "__main__":
    main()
