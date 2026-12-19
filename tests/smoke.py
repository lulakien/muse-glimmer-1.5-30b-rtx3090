import json, time, urllib.request, sys
B = "http://127.0.0.1:8030"
def post(p, body):
    r = urllib.request.Request(B + p, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
m = "muse-glimmer-1.5-30b"
t = time.time()
r = post("/v1/chat/completions", {"model": m, "max_tokens": 1024, "chat_template_kwargs": {"reasoning_effort": "low"},
    "messages": [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively. Code only."}]})
msg = r["choices"][0]["message"]; u = r["usage"]
print("REASONING:", (msg.get("reasoning") or msg.get("reasoning_content") or "")[:300])
print("CONTENT:", msg["content"][:600]); print(u, f"{time.time()-t:.1f}s")
# tool call
tools = [{"type": "function", "function": {"name": "get_weather", "description": "weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
r = post("/v1/chat/completions", {"model": m, "max_tokens": 1024, "tools": tools, "chat_template_kwargs": {"reasoning_effort": "low"},
    "messages": [{"role": "user", "content": "What's the weather in Ankara?"}]})
print("TOOL:", json.dumps(r["choices"][0]["message"].get("tool_calls"))[:300], r["choices"][0]["finish_reason"])
# raw decode speed, greedy 512 tokens
p = "def quicksort(arr):\n"
t = time.time(); r = post("/v1/completions", {"model": m, "prompt": p, "max_tokens": 512, "temperature": 0, "ignore_eos": True})
dt = time.time() - t; print(f"completion 512 tok greedy: {512/dt:.1f} tok/s (incl. prefill)")
