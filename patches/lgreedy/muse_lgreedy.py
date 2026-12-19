"""[lgreedy] Greedy target sampling without the full-vocabulary logits all-gather (opt-in: MUSE_LOCAL_GREEDY=1).

Stock flow per step (TP2): lm_head (vocab-parallel, [rows, 101024] per rank) -> all-gather of the full fp16 logits
([rows, 202048], copy engines, ~0.2 ms on the critical path) -> output multiplier + soft cap -> (rejection) sampler.

For a batch in which every request is greedy and nothing else reads the logits (no logprobs, no logits processing
of any kind, no grammar, no masked ids, no NaN counting, no sampling mask, no trace replay, no watermark, plain
rejection sampling), a greedy token depends only on the position of the row maximum. Here each rank:
  1. computes its shard through the model's own compute_logits with the gather turned into the identity (same
     elementwise multiplier / soft cap ops on the same fp16 values, so every local logit is bitwise the stock one;
     vocab padding / ids past the vocabulary are set to -inf, as LogitsProcessor does for its top-k path);
  2. takes its local maximum (first index among ties, NaN treated as -inf: vLLM's greedy_argmax semantics);
  3. all-gathers the (value, global id) pairs (16 bytes per row and rank, the host all-gather);
  4. builds the logits the stock sampler would see restricted to what greedy sampling can read: -inf everywhere
     except each rank's local maximum at its global id, with its exact value.
The stock (rejection) sampler then runs unchanged on that tensor. Its argmax over the row picks the larger of the
two candidates, the lower id (rank 0's) on a tie -- exactly the first-index argmax of the full row, so the sampled /
accepted tokens are identical. Rows containing NaN logits are the one exception (the model is broken there anyway).

Everything is decided from state that is replicated on every TP rank (the scheduler output), so both ranks always
take the same path; anything not covered keeps the stock path for that step.
"""
import functools
import os

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENABLED = os.environ.get("MUSE_LOCAL_GREEDY", "0") == "1"
_STATS = {"local": 0, "stock": 0}
_REPORT_EVERY = int(os.environ.get("MUSE_LOCAL_GREEDY_REPORT", "0"))  # log counts every N steps (0 = never)


def _identity(x):
    return x


def _first_argmax(x: torch.Tensor) -> torch.Tensor:
    """First index of the row maximum, NaN as -inf (vLLM's greedy_argmax, which skips fp16 inputs only because its
    wrapper filters dtypes: the Triton kernels upcast to fp32 on load, exact for fp16)."""
    from vllm.triton_utils import triton
    from vllm.v1.worker.gpu.sample.greedy_argmax import _argmax_finish, _argmax_partial

    rows, vocab = x.shape
    out = torch.empty(rows, dtype=torch.int64, device=x.device)
    if rows == 0:
        return out
    block = 4096
    splits = triton.cdiv(vocab, block)
    values = torch.empty((rows, splits), dtype=torch.float32, device=x.device)
    indices = torch.empty((rows, splits), dtype=torch.int32, device=x.device)
    _argmax_partial[(rows, splits)](x, values, indices, vocab, x.stride(0), splits, block, num_warps=4)
    _argmax_finish[(rows,)](values, indices, out, splits, triton.next_power_of_2(splits), num_warps=1)
    return out


def _eligible(runner, input_batch, grammar_output) -> bool:
    try:
        from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() < 2 or get_pp_group().world_size != 1:
            return False
        if input_batch.num_reqs == 0 or grammar_output is not None:
            return False
        if runner.batch_sharder is not None or runner.masked_token_ids is not None:
            return False
        sampler = runner.sampler
        if sampler is None or type(sampler).__name__ != "Sampler":  # watermark samplers subclass it
            return False
        idx = input_batch.idx_mapping_np
        if not bool(np.all(sampler.sampling_states.temperature.np[idx] == 0.0)):
            return False
        if bool(np.any(sampler.needs_logits_processing[idx])) or bool(np.any(sampler.may_mask_logits[idx])):
            return False
        if sampler.get_logprobs_dims(idx) is not None:
            return False
        if sampler.compute_nans or sampler.return_sampling_mask or sampler.trace_replay_state is not None:
            return False
        if input_batch.num_draft_tokens != 0:
            rs = runner.rejection_sampler
            if rs is None or type(rs).__name__ != "RejectionSampler":
                return False
            if (rs.watermark_key is not None or rs.synthetic_conditional_rates is not None
                    or rs.use_block_verification or rs.fly_window_size or rs.enable_adaptive_verification):
                return False
        m = runner.model_state.model
        lm_head, lp = getattr(m, "lm_head", None), getattr(m, "logits_processor", None)
        if lm_head is None or lp is None or lp.logits_as_input or getattr(lm_head, "tp_size", 1) < 2:
            return False
        if not hasattr(lm_head, "shard_indices"):
            return False
        return True
    except Exception:  # anything unexpected: stock path
        logger.exception("[lgreedy] eligibility check failed; stock path")
        return False


def _local_greedy_logits(runner, hidden_states: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather

    m = runner.model_state.model
    lp, lm_head = m.logits_processor, m.lm_head
    lp._gather_logits = _identity  # instance attribute: this call only
    try:
        local = m.compute_logits(hidden_states)  # [rows, shard] with the model's own post-processing
    finally:
        del lp._gather_logits
    local = local.contiguous()
    lp._mask_outside_vocab(local, lm_head)  # vocab padding / ids past org_vocab_size -> -inf (sliced off in stock)
    rows = local.shape[0]
    idx = _first_argmax(local)
    val = local.gather(1, idx[:, None])[:, 0].float()  # fp16 -> fp32 exact
    gid = (idx + lm_head.shard_indices.org_vocab_start_index).float()  # < 2^24: exact
    pairs = torch.stack([val, gid, torch.zeros_like(val), torch.zeros_like(val)], dim=1).contiguous()  # 16 B/row
    tp = get_tensor_model_parallel_world_size()
    g = tensor_model_parallel_all_gather(pairs, dim=0).view(tp, rows, 4)
    out = torch.full((rows, lp.org_vocab_size), float("-inf"), dtype=local.dtype, device=local.device)
    out.scatter_(1, g[:, :, 1].t().long().contiguous(), g[:, :, 0].t().to(local.dtype).contiguous())
    return out


_ACTIVE = None  # the runner whose sample() is on the local path right now (one model runner per worker process)


def _wrap_model_state(ms_cls) -> None:
    """Wrap ms_cls.compute_sample_logits once: while a sample() call is on the local path it returns the sparse
    logits, otherwise the original runs."""
    if getattr(ms_cls.compute_sample_logits, "_muse_lgreedy", False):
        return
    orig = ms_cls.compute_sample_logits

    @functools.wraps(orig)
    def compute_sample_logits(self, hidden_states):
        r = _ACTIVE
        if r is not None and r.model_state is self:
            return _local_greedy_logits(r, hidden_states)
        return orig(self, hidden_states)

    compute_sample_logits._muse_lgreedy = True
    ms_cls.compute_sample_logits = compute_sample_logits


def install(module) -> None:
    cls = module.GPUModelRunner
    if getattr(cls.sample, "_muse_lgreedy", False):
        return
    orig = cls.sample

    @functools.wraps(orig)
    def sample(self, hidden_states, input_batch, grammar_output):
        global _ACTIVE
        if ENABLED and _eligible(self, input_batch, grammar_output):
            _STATS["local"] += 1
            _wrap_model_state(type(self.model_state))
            _ACTIVE = self
            try:
                out = orig(self, hidden_states, input_batch, grammar_output)
            finally:
                _ACTIVE = None
        else:
            _STATS["stock"] += 1
            out = orig(self, hidden_states, input_batch, grammar_output)
        if _REPORT_EVERY and (_STATS["local"] + _STATS["stock"]) % _REPORT_EVERY == 0:
            logger.info("[lgreedy] steps: local %d, stock %d", _STATS["local"], _STATS["stock"])
        return out

    sample._muse_lgreedy = True
    cls.sample = sample
    logger.info("[lgreedy] local greedy argmax %s on %s.GPUModelRunner.sample",
                "ENABLED" if ENABLED else "installed but disabled (MUSE_LOCAL_GREEDY=0)", module.__name__)
