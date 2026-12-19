#!/usr/bin/env python3
"""Fail-fast checks of the server features the quality harness relies on (BASE env, default :8030).

1. /tokenize renders a conversation with tools, reasoning and a tool call (arguments as a JSON string), and the
   reasoning effort reaches the template. History reasoning must be sent as `reasoning`: /v1/chat/completions renames
   the deprecated `reasoning_content` to `reasoning` before rendering, /tokenize does not (it silently drops it).
2. /inference/v1/generate (needs --enable-scale-out) returns prompt_token_id_logprobs, and its value for the actual
   next token equals prompt_logprobs' value for that token.
"""
import base64
import io
import json
import os
import sys
import urllib.request

import numpy as np

BASE = os.environ.get("BASE", "http://127.0.0.1:8030").rstrip("/")
MODEL = os.environ.get("MODEL", "muse-glimmer-1.5-30b")


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}}]
msgs = [{"role": "user", "content": "Open main.py"},
        {"role": "assistant", "content": "", "reasoning": "I should read the file.",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file",
                                                                       "arguments": "{\"path\": \"main.py\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "print('hi')"},
        {"role": "assistant", "content": "It prints hi."}]
r = post("/tokenize", {"model": MODEL, "messages": msgs, "tools": tools, "add_generation_prompt": False,
                       "chat_template_kwargs": {"reasoning_effort": "high"}})
ids = r["tokens"]
text = post("/detokenize", {"model": MODEL, "tokens": ids})["prompt"]
assert "Reasoning strength: 256" in text, "reasoning effort did not reach the template"
assert '<atem:parameter name="path">main.py</atem:parameter>' in text, "tool call not rendered"
assert "I should read the file." in text, "reasoning not rendered"
r2 = post("/tokenize", {"model": MODEL, "messages": [m | {"reasoning_content": m["reasoning"]} if "reasoning" in m else m
                                                    for m in [{k: v for k, v in x.items()} for x in msgs]],
                        "tools": tools, "add_generation_prompt": False,
                        "chat_template_kwargs": {"reasoning_effort": "high"}})
print(f"(both reasoning keys -> {len(r2['tokens'])} tokens, reasoning only -> {len(ids)})")
print(f"tokenize OK: {len(ids)} tokens")

g = post("/inference/v1/generate", {"model": MODEL, "token_ids": ids, "output_mode": "tokens",
                                    "sampling_params": {"max_tokens": 1, "temperature": 0.0, "detokenize": False,
                                                        "prompt_logprobs": 1,
                                                        "prompt_logprob_token_ids": [[ids[i + 1], 0]
                                                                                     for i in range(len(ids) - 1)]}})
arr = np.load(io.BytesIO(base64.b64decode(g["prompt_token_id_logprobs"])), allow_pickle=False)
plp = g["prompt_logprobs"]
assert arr.shape == (len(ids) - 1, 2), arr.shape
d = [abs(arr[i, 0] - plp[i + 1][str(ids[i + 1])]["logprob"]) for i in range(len(ids) - 1)]
print(f"generate OK: token-id logprobs {arr.shape}, max |token-id lp - prompt lp| = {max(d):.3g}")
if max(d) > 1e-3:
    sys.exit("token-id logprobs disagree with prompt_logprobs")
