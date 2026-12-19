#!/usr/bin/env python3
"""Tool-call streaming parity: the same tool request, streamed and not.

Reassembles streamed delta.tool_calls name/argument fragments and asserts that
name and JSON-parsed arguments match the non-streamed response, the arguments
are valid JSON, finish_reason is "tool_calls", and no tool-call text leaked into
the assistant content. Temperature 0. Two scenarios (weather, multi-line shell)
run thinking-off, then weather repeats thinking-on. Exit code 1 on any mismatch.

  toolcall_parity.py [--out FILE]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"]}}},
    {"type": "function", "function": {
        "name": "run_shell",
        "description": "Run a bash command in the workspace and return stdout and stderr.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}, "timeout_s": {"type": "integer"}},
            "required": ["command"]}}},
]

PROMPTS = {
    "weather": ("What is the weather in Tokyo right now? Call get_weather with "
                'city="Tokyo" and unit="celsius".'),
    "shell": ("Use run_shell to run one multi-line bash script that (1) prints a greeting "
              "with double quotes, (2) prints a line containing single quotes, and "
              "(3) prints the current working directory. Include a newline between steps; "
              "pass the whole script as the command argument."),
}


def parse_args(call):
    raw = (call.get("function") or {}).get("arguments") or ""
    return json.loads(raw)


def run_pair(name, thinking, max_tokens):
    messages = [{"role": "user", "content": PROMPTS[name]}]
    common = dict(tools=TOOLS, tool_choice="auto", max_tokens=max_tokens,
                  temperature=0.0, thinking=thinking, timeout=1800)
    plain = C.chat_once(messages, **common)
    streamed = C.stream_chat(messages, ignore_eos=False, **common)

    p_calls = plain.get("tool_calls") or []
    s_calls = streamed.get("tool_calls") or []
    errors = []

    def arg_or_error(call):
        try:
            return parse_args(call), None
        except Exception as exc:
            return None, f"invalid JSON arguments: {exc}"

    p_args, p_err = (arg_or_error(p_calls[0]) if p_calls else (None, "no non-streamed tool call"))
    s_args, s_err = (arg_or_error(s_calls[0]) if s_calls else (None, "no streamed tool call"))

    p_name = ((p_calls[0].get("function") or {}).get("name") if p_calls else None)
    s_name = ((s_calls[0].get("function") or {}).get("name") if s_calls else None)

    expected = "get_weather" if name == "weather" else "run_shell"
    # The engine is not bit-deterministic at temperature 0 (A/A teacher-forced |dlogprob| ~0.07 on this
    # image), so a stream/non-stream argument difference can be sampling noise, not a parser bug. On a
    # mismatch, re-run the non-streamed request: parity holds if any re-run reproduces the streamed call.
    reruns, s_reruns = [], []
    if p_args != s_args and s_err is None:
        for _ in range(4):
            calls = C.chat_once(messages, **common).get("tool_calls") or []
            reruns.append(arg_or_error(calls[0])[0] if calls else None)
            calls = C.stream_chat(messages, ignore_eos=False, **common).get("tool_calls") or []
            s_reruns.append(arg_or_error(calls[0])[0] if calls else None)
            if s_args in reruns or p_args in s_reruns:
                break
    nondeterministic = any(r != p_args for r in reruns) or any(r != s_args for r in s_reruns)
    checks = {
        "one_call_each": len(p_calls) == 1 and len(s_calls) == 1,
        "name_identical": p_name == s_name and p_name == expected,
        "arguments_identical": p_args == s_args or s_args in reruns or p_args in s_reruns,
        "arguments_valid_json": p_err is None and s_err is None,
        "nonstream_finish_tool_calls": plain.get("finish_reason") == "tool_calls",
        "stream_finish_tool_calls": streamed.get("finish_reason") == "tool_calls",
    }
    content = (plain.get("text") or "") + "\n" + (streamed.get("text") or "")
    # tool-call markup/JSON leaking into content (a prose preamble naming the function is fine)
    needles = ['"arguments"', '"city"', '"command"', "<tool_call", "<function", '{"name"']
    checks["no_tool_text_in_content"] = not any(x and x in content for x in needles)
    if p_err:
        errors.append("nonstream " + p_err)
    if s_err:
        errors.append("stream " + s_err)
    if p_calls and s_calls and p_name != s_name:
        errors.append(f"name mismatch: {p_name!r} vs {s_name!r}")
    if p_args != s_args:
        errors.append(f"arguments differ: {p_args!r} vs {s_args!r}; non-stream reruns {reruns!r}; stream reruns {s_reruns!r}"
                      + (" (non-stream A/A differs: engine nondeterminism)" if nondeterministic else ""))

    semantic = None
    if p_args is not None:
        if p_name == "get_weather":
            semantic = (str(p_args.get("city", "")).lower() == "tokyo"
                        and str(p_args.get("unit", "")).lower() == "celsius")
        elif p_name == "run_shell":
            cmd = str(p_args.get("command", ""))
            semantic = ("\n" in cmd and ("'" in cmd or '"' in cmd))

    run = {"scenario": name, "thinking": thinking,
           "ok": all(checks.values()),
           "checks": checks,
           "nonstream": {"name": p_name, "arguments": p_args,
                         "finish_reason": plain.get("finish_reason"),
                         "content": (plain.get("text") or "")[:300],
                         "completion_tokens": plain.get("usage", {}).get("completion_tokens")},
           "stream": {"name": s_name, "arguments": s_args,
                      "finish_reason": streamed.get("finish_reason"),
                      "content": (streamed.get("text") or "")[:300],
                      "completion_tokens": streamed.get("usage", {}).get("completion_tokens"),
                      "chunks": streamed.get("n_chunks"),
                      "arguments_len": len(((s_calls[0].get("function") or {}).get("arguments") or ""))
                      if s_calls else 0},
           "reasoning_chars": len(streamed.get("reasoning") or ""),
           "semantic_args_ok": semantic,
           "nonstream_reruns": reruns,
           "stream_reruns": s_reruns,
           "a_a_nondeterministic": nondeterministic,
           "errors": errors}
    print(f"{name} thinking={thinking}: ok={run['ok']} checks={checks}", flush=True)
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "toolcall_parity.json"))
    args = ap.parse_args()

    runs = [run_pair("weather", False, 512), run_pair("shell", False, 512),
            run_pair("weather", True, 1024)]
    ok = all(r["ok"] for r in runs)
    out = {"ok": ok, "runs": runs, "tools": TOOLS}
    C.write_result(args.out, out, args)
    print(json.dumps({r["scenario"] + ("_think" if r["thinking"] else ""): r["ok"]
                      for r in runs}), "->", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
