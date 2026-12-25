#!/usr/bin/env python3
"""[adaptk] CPU test of the overlay itself: import hook on stub vLLM modules, table choice, modes, mode file, off state."""
import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
PATCH = os.path.join(HERE, "..", "patches", "adaptk")
tmp = tempfile.mkdtemp()
stub = os.path.join(tmp, "vllm")
os.makedirs(os.path.join(stub, "v1/core/sched"))
os.makedirs(os.path.join(stub, "config"))
for d in ("", "v1", "v1/core", "v1/core/sched", "config"):
    open(os.path.join(stub, d, "__init__.py"), "w").close()
with open(os.path.join(stub, "v1/core/sched/scheduler.py"), "w") as fh:
    fh.write("import logging\nlogger = logging.getLogger('x')\nclass Scheduler:\n    lookup = [0]\n"
             "    def __init__(self):\n        self.num_spec_tokens, self.dynamic_sd_lookup, self.running, self.requests = 15, self.lookup, [], {}\n"
             "    def update_from_output(self, out, result):\n        return 'ok'\n")
with open(os.path.join(stub, "config/vllm.py"), "w") as fh:
    fh.write("class VllmConfig:\n    def get_decode_cudagraph_query_lens(self, q):\n        return {q: 8}\n")
sys.path[:0] = [tmp, PATCH]

sys.dont_write_bytecode = True
os.environ.pop("MUSE_ADAPTK", None)
import adaptk  # noqa: E402

assert not hasattr(adaptk, "AdaptiveK") and not any(type(f).__module__ == "adaptk" for f in sys.meta_path)  # off without env
del sys.modules["adaptk"]
modefile = os.path.join(tmp, "mode")
os.environ.update(MUSE_ADAPTK="3/7/11/15", MUSE_ADAPTK_TABLE=os.path.join(PATCH, "steptable.json"), MUSE_ADAPTK_MODEFILE=modefile)
import adaptk  # noqa: E402,F811
from vllm.config.vllm import VllmConfig  # noqa: E402
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402

s = Scheduler()
look = s.dynamic_sd_lookup
assert isinstance(look, adaptk.AdaptiveK)


Scheduler.lookup = None  # server started without SPEC_SCHEDULE: refuse instead of silently drafting 15 everywhere
try:
    Scheduler()
    raise AssertionError("no schedule was accepted")
except ValueError:
    Scheduler.lookup = [0]


def step(accepted, k, n):
    ids = [f"r{i}" for i in range(n)]
    s.requests = dict.fromkeys(ids)
    s.running = [NS(request_id=i, num_output_tokens=5, num_output_placeholders=0, num_tokens=1000) for i in ids]
    out = NS(scheduled_spec_decode_tokens={i: [0] * k for i in ids}, num_scheduled_tokens=dict.fromkeys(ids, k + 1),
             total_num_scheduled_tokens=n * (k + 1))
    assert s.update_from_output(out, NS(req_ids=ids, sampled_token_ids=[[0] * (accepted + 1)] * n)) == "ok"
    return look[n]


for _ in range(20):
    k = step(15, 15, 1)
assert k == 15, k  # every draft right
for _ in range(20):
    k = step(1, 7, 4)
assert k == 3, k  # half of the drafts wrong, 4 streams: 16 rows are the cheap step
s.running.append(NS(request_id="new", num_output_tokens=0, num_output_placeholders=0, num_tokens=90000))
assert look[5] == 3  # a prompt still being prefilled is not a stream
s._ps_next_is_prefill = True
assert look[4] == 15
s._ps_next_is_prefill = False
s.requests = {}
look.prune(s.requests)
assert not look.stats
for text, want in (("11/7", (11, 7, 7)), ("15", (15, 15, 15)), ("bad", (15, 15, 15)), ("", (15, 15, 15)), ("7/3", (7, 3, 3)), ("5", (7, 3, 3))):
    with open(modefile, "w") as fh:
        fh.write(text)
    assert (look[1], look[2], look[8]) == want, text
with open(modefile, "w") as fh:
    fh.write("cycle")
assert {look[1] for _ in range(80)} == {3, 7, 11, 15}
assert look.step_ms(1, 15, 65536) - look.step_ms(1, 15, 0) > look.step_ms(1, 7, 65536) - look.step_ms(1, 7, 0)
assert look.step_ms(20, 3, 0) == look.step_ms(8, 3, 0)  # more streams than the table

c = VllmConfig()
c.num_speculative_tokens, c.scheduler_config = 15, NS(max_num_seqs=8)
c.speculative_config = NS(uses_dynamic_speculative_decoding=lambda: True)
assert c.get_decode_cudagraph_query_lens(16) == {4: 8, 8: 8, 12: 8, 16: 8}
with open(os.path.join(PATCH, "steptable.json")) as fh:
    assert len(json.load(fh)["ms"]) == 8
print("adaptk: all checks passed")
