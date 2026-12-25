"""[segtok] Per-message tokenization == full encode? CPU only, inside the image (or `docker exec` in a running server):
python3 test_segtok.py MODEL_DIR   (needs segtok.py next to it)"""
import glob
import os
import random
import sys
import time

os.environ["MUSE_SEGTOK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import segtok  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(sys.argv[1])
seg = segtok.Segmenter(tok)
assert seg.ok
full = lambda s: tok(s, add_special_tokens=False, truncation=True, max_length=10 ** 7)["input_ids"]  # noqa: E731
rng = random.Random(0)

# 1. chat-template conversations with tools, reasoning, tool calls and system reminders, growing turn by turn
src = [open(f, errors="ignore").read() for f in sorted(glob.glob("/usr/local/lib/python3.14/dist-packages/vllm/v1/**/*.py", recursive=True))]
src = [s for s in src if len(s) > 2000]
tools = [{"type": "function", "function": {"name": "bash", "description": "run a command", "parameters": {
    "type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}]
msgs, t_full, t_seg, n = [{"role": "system", "content": "You are a coding agent."}], [], [], 0
for turn in range(24):
    msgs += [{"role": "user", "content": f"Look at file {turn}: ığüşöç 中文 \U0001f600\r\n"},
             {"role": "assistant", "reasoning": f"I should read it. <|eot|> is text here {turn}", "content": "Reading.\n",
              "tool_calls": [{"id": f"c{turn}", "type": "function", "function": {"name": "bash", "arguments": {"cmd": f"cat f{turn}"}}}]},
             {"role": "tool", "tool_call_id": f"c{turn}", "content": rng.choice(src)[:20000]},
             {"role": "system", "content": f"reminder {turn}"}]
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)
    a = time.perf_counter(); ref = full(text); b = time.perf_counter(); got = seg.encode(text); c = time.perf_counter()
    assert ref == got, turn
    t_full.append(b - a); t_seg.append(c - b); n = len(ref)
print(f"chat: 24 growing turns identical; last: {n} tokens, full {t_full[-1]*1e3:.1f} ms, per message {t_seg[-1]*1e3:.1f} ms")

# 2. random strings around special tokens, partial special tokens and awkward whitespace
bits = list(seg.ids)[:40] + ["<|start", "|>", "<|", " ", "  ", "\n", "\r\n", "\t", "a", "don't", "É", "é", "中", "\U0001f600",
                             "\u200d", "ا", "123", "4567", "://", "x" * 30, "\u00a0"]
for i in range(20000):
    s = "".join(rng.choice(bits) for _ in range(rng.randrange(1, 14)))
    assert full(s) == seg.encode(s), repr(s)
print("random: 20000 strings identical")
