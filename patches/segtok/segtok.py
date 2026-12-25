"""[segtok] Tokenize a chat prompt one message piece at a time and remember the pieces (API server, loaded by segtok.pth).

vLLM renders the whole conversation to one string and runs the tokenizer over all of it on every turn: ~2 us per token,
so ~150 ms of a warm turn's time to first token at 64K and ~300 ms at 131K. The special tokens (<|start|>, <|message|>,
<|eot|>, ...) are hard split points of this tokenizer (no normalizer; no added token strips whitespace or asks for word
boundaries), so the pieces between them can be encoded on their own and looked up on the next turn. Same ids, checked:
patches/segtok/test_segtok.py; MUSE_SEGTOK_CHECK=1 compares every request with the full encode and logs a mismatch.
Falls back to vLLM's path for short prompts, offsets, explicit truncation, added BOS, or a tokenizer without that property.
"""
import os
import sys

if os.environ.get("MUSE_SEGTOK", "0") == "1":
    import importlib.abc
    import importlib.util
    import re
    import threading
    from array import array
    from collections import OrderedDict

    _MIN_CHARS = int(os.environ.get("MUSE_SEGTOK_MIN_CHARS", "8192"))
    _CACHE_CHARS = int(os.environ.get("MUSE_SEGTOK_CACHE_CHARS", str(64 << 20)))  # ~5 bytes of RAM per character
    _CHECK = os.environ.get("MUSE_SEGTOK_CHECK", "0") == "1"

    class Segmenter:
        def __init__(self, tokenizer):
            self.ok = False
            backend = getattr(tokenizer, "backend_tokenizer", None)
            added = getattr(tokenizer, "added_tokens_decoder", None)
            if backend is None or not added or backend.normalizer is not None or backend.padding is not None:
                return
            if any(t.normalized or t.lstrip or t.rstrip or t.single_word for t in added.values()):
                return
            if getattr(tokenizer, "split_special_tokens", False):
                return
            self.ids = {t.content: i for i, t in added.items()}
            self.split = re.compile("(" + "|".join(map(re.escape, sorted(self.ids, key=len, reverse=True))) + ")").split
            self.tokenizer, self.cache, self.chars, self.lock = tokenizer, OrderedDict(), 0, threading.Lock()
            self.ok = True

        def encode(self, text):
            out = []
            for piece in self.split(text):
                if not piece:
                    continue
                i = self.ids.get(piece)
                if i is not None:
                    out.append(i)
                    continue
                with self.lock:
                    ids = self.cache.get(piece)
                    if ids is not None:
                        self.cache.move_to_end(piece)
                if ids is None:
                    ids = array("i", self.tokenizer(piece, add_special_tokens=False)["input_ids"])
                    with self.lock:
                        if piece not in self.cache:
                            self.cache[piece] = ids
                            self.chars += len(piece)
                            while self.chars > _CACHE_CHARS and len(self.cache) > 1:
                                self.chars -= len(self.cache.popitem(last=False)[0])
                out.extend(ids)
            return out

    def _patch(mod):
        cls = mod.BaseHfRenderer
        orig = cls._tokenize_prompt

        def _tokenize_prompt(self, prompt, params):
            text = prompt["prompt"]
            kw = params.get_encode_kwargs()
            if (len(text) < _MIN_CHARS or kw.get("add_special_tokens") or params.truncate_prompt_tokens is not None
                    or self._wants_offsets(prompt, params)):
                return orig(self, prompt, params)
            seg = self.__dict__.get("_segtok")
            if seg is None:
                seg = self._segtok = Segmenter(self.get_tokenizer())
                mod.logger.info("[segtok] per-message tokenizer cache %s", "on" if seg.ok else "off: unsupported tokenizer")
            if not seg.ok:
                return orig(self, prompt, params)
            ids = seg.encode(text)
            limit = kw.get("max_length")
            if limit is not None and len(ids) > limit:  # too long: let vLLM truncate and report it
                return orig(self, prompt, params)
            if _CHECK:
                ref = list(orig(self, prompt, params)["prompt_token_ids"])
                (mod.logger.info if ref == ids else mod.logger.error)(
                    "[segtok] check: %d tokens, %s", len(ids), "identical" if ref == ids else "MISMATCH")
            return self._build_tokens_prompt(ids, prompt)

        cls._tokenize_prompt = _tokenize_prompt

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "vllm.renderers.hf":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
