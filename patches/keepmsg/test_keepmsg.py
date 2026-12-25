"""[keepmsg] CPU only, inside the image: python3 test_keepmsg.py MODEL_DIR CHAT_TEMPLATE [stock]
Raw model output -> parser (whole and streamed) -> chat template == the same text? And do string arguments survive?
`stock` = the overlay is off; then the cases it fixes must fail."""
import json
import logging
import sys

logging.disable(50)
from transformers import AutoTokenizer  # noqa: E402
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest  # noqa: E402
from vllm.parser import ParserManager  # noqa: E402

tok, tpl, stock = AutoTokenizer.from_pretrained(sys.argv[1]), open(sys.argv[2]).read(), "stock" in sys.argv
TOOLS = [{"type": "function", "function": {"name": "write", "description": "d", "parameters": {"type": "object",
          "properties": {"content": {"type": "string"}, "n": {"type": "integer"}, "flag": {"type": "boolean"}},
          "required": ["content"]}}}]
S = "<|start|>assistant to="
U = [{"role": "user", "content": "x"}]
render = lambda ms, g: tok.apply_chat_template(ms, tools=TOOLS, chat_template=tpl, tokenize=False,  # noqa: E731
                                               add_generation_prompt=g, reasoning_effort="xhigh")
PRE = render(U, True)
PID = tok(PRE, add_special_tokens=False)["input_ids"]


def call(text="plain text"):
    return (S + 'write<|message|><atem:function_calls>\n<atem:invoke name="write">\n<atem:parameter name="content">' + text
            + '</atem:parameter>\n<atem:parameter name="n">3</atem:parameter>\n<atem:parameter name="flag">true'
            '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')


THINK, SAY = S + "self<|message|>Think <b> hard.<|eom|>", S + "commentary<|message|>Mapping the parser first.<|eom|>"
CASES = {  # name: (raw output, does stock vLLM fail it?)
    "think, call": (THINK + call() + "<|eot|>", False), "call": (call() + "<|eot|>", False),
    "think, answer": (THINK + S + "user<|message|>Done <i>.<|eot|>", False),
    "answer": (S + "user<|message|>Done.<|eot|>", False),
    "think, status, call": (THINK + SAY + call() + "<|eot|>", True), "status, call": (SAY + call() + "<|eot|>", True),
    "think, status, 2 calls": (THINK + SAY + call() + "<|eom|>" + call("b") + "<|eot|>", True)}
for v in ('{"name": "x", "v": 1}\n', "42", "true", "null", "[1, 2]", '"quoted"'):
    CASES["string argument " + repr(v)] = (THINK + call(v) + "<|eot|>", True)


def parser():
    q = ChatCompletionRequest(model="x", messages=U, tools=TOOLS, tool_choice="auto")
    p = ParserManager.get_parser(tool_parser_name="muse_glimmer", reasoning_parser_name="muse_glimmer",
                                 enable_auto_tools=True)(tok, q.tools)
    return p, p.adjust_request(q)


def whole(raw):
    p, q = parser()
    r, c, t = p.parse(raw, q, enable_auto_tools=True)
    return r, c, [(k.name, k.arguments) for k in t or []]


def streamed(raw, step):
    p, q = parser()
    ids, r, c, calls = tok(raw, add_special_tokens=False)["input_ids"], "", "", {}
    for i in range(0, len(ids), step):
        d = p.parse_delta(tok.decode(ids[i:i + step]), ids[i:i + step], q, prompt_token_ids=PID, finished=i + step >= len(ids))
        if d is None:
            continue
        r, c = r + (d.reasoning or ""), c + (d.content or "")
        for k in d.tool_calls or []:
            e = calls.setdefault(k.index, ["", ""])
            e[0] += k.function.name or ""
            e[1] += k.function.arguments or ""
    return r, c, [tuple(e) for e in calls.values()]


def back(r, c, calls):
    m = {"role": "assistant", **({"reasoning": r} if r else {}), **({"content": c} if c else {})}
    if calls:
        m["tool_calls"] = [{"id": str(i), "type": "function", "function": {"name": n, "arguments": json.loads(a)}}
                           for i, (n, a) in enumerate(calls)]
    return render(U + [m], False)[len(PRE):]


bad = 0
for name, (raw, stock_fails) in CASES.items():
    raw = raw[len("<|start|>assistant"):]  # the prompt already ends with it
    for how, got in [("whole", whole(raw))] + [(f"streamed by {k}", streamed(raw, k)) for k in (1, 3, 16)]:
        args = [json.loads(a) for _, a in got[2]]
        ok = back(*got) == raw and all(isinstance(a["content"], str) and a["n"] == 3 and a["flag"] is True for a in args)
        if ok == (stock and stock_fails):
            bad += 1
            print("WRONG", name, "|", how, got)
print(("stock: only the known cases fail" if stock else "all cases survive the round trip") if not bad else f"{bad} wrong",
      f"({len(CASES)} cases x 4)")
sys.exit(bool(bad))
