"""When muse_pov_hook lets the last layer skip rows (NO_LOGITS, LAST_ROW), against vLLM's own PromptLogprobsWorker. CPU only.

  docker run --rm --network none -e CUDA_VISIBLE_DEVICES= -e MUSE_PREFILL_OVERLAP=1 -e MUSE_POV_SKIP_LAST=1 -e MUSE_POV_LAST_ROW=1 \
    -v $PWD/patches/pov:/pov:ro --entrypoint python3 $IMAGE /pov/test_hook.py
"""
import os
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import muse_pov_hook as H  # noqa: E402
from vllm.v1.worker.gpu.sample import prompt_logprob as PL  # noqa: E402

PL.async_tensor_h2d = lambda a, device, dtype: torch.from_numpy(a).to(dtype)  # the real one pins memory: needs a driver

P = sys.modules["muse_pov"] = types.ModuleType("muse_pov")
P.NO_LOGITS = P.LAST_ROW = False


class Runner:
    def __init__(self, reqs):
        self.prompt_logprobs_worker = PL.PromptLogprobsWorker(8, torch.device("cpu"))
        for i, (_, _, _, sp) in enumerate(reqs):
            self.prompt_logprobs_worker.add_request(f"r{i}", i, sp)
        self.reqs = reqs

    def prepare_inputs(self):
        done, new, total = (np.array([r[i] for r in self.reqs]) for i in range(3))
        pre = np.minimum(done, total) < total
        return NS(num_reqs=len(self.reqs), has_prefill=bool(pre.any()), is_prefilling_np=pre, num_computed_tokens_np=done,
                  prefill_len_np=total, query_start_loc_np=np.concatenate([[0], np.cumsum(new)]), idx_mapping_np=np.arange(len(new)))

    def execute_model(self, fail=False):
        self.prepare_inputs()
        self.seen = P.NO_LOGITS, P.LAST_ROW
        if fail:
            raise RuntimeError


H._HOOKS[H._RUNNER](NS(GPUModelRunner=Runner))
sp = lambda n=None, ids=None: NS(prompt_logprobs=n, prompt_logprob_start=0, prompt_logprob_token_ids=ids)
plain, ids = sp(), sp(ids=np.zeros((4, 2), np.int64))
CASES = [  # (computed, scheduled, prefill length, sampling params) per request -> (NO_LOGITS, LAST_ROW)
    ([(0, 4096, 9000, plain)], (True, False)),
    ([(8192, 808, 9000, plain)], (False, True)),
    ([(0, 200, 200, plain)], (False, True)),
    ([(0, 4096, 9000, sp(0))], (False, False)), ([(8192, 808, 9000, sp(5))], (False, False)),
    ([(0, 4096, 9000, ids)], (False, False)), ([(8192, 808, 9000, ids)], (False, False)),
    ([(0, 2000, 9000, plain), (0, 2000, 5000, plain)], (True, False)),
    ([(0, 2000, 9000, plain), (4000, 1000, 5000, plain)], (False, False)),  # one prompt ends in the step
    ([(0, 2000, 9000, plain), (0, 2000, 5000, ids)], (False, False)),
    ([(5000, 8, 4000, plain), (0, 2000, 9000, plain)], (False, False)),  # a decoding request in the batch
    ([(5000, 8, 4000, plain)], (False, False)),
]
for reqs, want in CASES:
    r = Runner(reqs)
    r.execute_model()
    assert r.seen == want, (reqs, r.seen, want)
    assert not P.NO_LOGITS and not P.LAST_ROW
r = Runner(CASES[1][0])
try:
    r.execute_model(fail=True)
except RuntimeError:
    pass
assert r.seen == (False, True) and not P.LAST_ROW  # reset after a failed step too
print("ALL OK")
