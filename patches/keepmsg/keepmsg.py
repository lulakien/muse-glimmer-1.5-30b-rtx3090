"""[keepmsg] Return everything the model wrote (API server parser flags, loaded by keepmsg.pth; no replaced files).

vLLM's muse_glimmer parsers run in a compatibility mode that loses two things; its newer `muse` parsers do not, but they
compile ~4,000 regexes per request (~270 ms before the first token). So keep the fast parsers and change their flags.
 MUSE_KEEPMSG=1       `to=commentary` messages (the short status line before a tool call) are returned as content.
                      Stock drops them: the client never sees them, and the next prompt lacks them, so the KV after that
                      point (often a whole file in a tool call) is prefilled again. The chat template writes content +
                      tool_calls back as the same commentary message, token for token.
 MUSE_KEEPSTR=1       a tool argument the schema calls a string stays a string. Stock JSON-decodes every argument:
                      writing `{"a": 1}` to a file sends the client an object, `42` a number, `null` nothing.
Not restored: status lines around several thinking blocks, or before a final answer, are joined (same text, other order).
"""
import os
import sys

_MSG = os.environ.get("MUSE_KEEPMSG", "0") == "1"
_STR = os.environ.get("MUSE_KEEPSTR", "0") == "1"

if _MSG or _STR:
    import importlib.abc
    import importlib.util
    import logging

    def _reasoning(mod):
        if _MSG:
            assert mod.MuseGlimmerReasoningParser._glimmer_compat is True  # vLLM changed: look again
            mod.MuseGlimmerReasoningParser._glimmer_compat = False

    def _tools(mod):
        cls = mod.MuseGlimmerToolParser
        if _MSG:
            assert "commentary" not in cls._content_recipients
            cls._content_recipients = ("user", "commentary")
            cls._reasoning_recipients = (None, "self")
            cls._non_tool_recipients = ("self", "user", "commentary", "developer")
        if _STR:
            assert cls._preserve_string_parameters is False
            cls._preserve_string_parameters = True
        logging.getLogger("vllm.keepmsg").info("[keepmsg] status messages %s, string arguments %s",
                                               "kept" if _MSG else "stock", "kept" if _STR else "stock")

    _HOOKS = {"vllm.reasoning.muse_glimmer_reasoning_parser": _reasoning,
              "vllm.tool_parsers.muse_glimmer_tool_parser": _tools}

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            patch = _HOOKS.pop(name, None)
            if patch is None:
                return None
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                patch(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
