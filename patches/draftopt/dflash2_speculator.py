# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import os
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        _, index = gumbel_noised_argmax(
            scores,
            candidates,
            mask & valid,
            spec_step_seed(seed, step),
            sample_pos,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )

        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index


@triton.jit
def _cache_draft_logits_kernel(
    draft_logits_ptr,
    cached_candidate_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_row_mapping_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    flat = tl.program_id(0)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    row = draft_logits_row(req_state, draft_logits_row_mapping_ptr)
    mask = (row >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    cache_base = (row * num_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask)
    logits_base = (
        draft_logits_ptr + row * draft_logits_stride_0 + step * draft_logits_stride_1
    )
    tl.store(logits_base + old_token_ids, -float("inf"), mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask)
    tl.store(logits_base + token_ids, scores, mask=mask)
    tl.store(cached_candidate_ptr + cache_base + offsets, token_ids, mask=mask)


class CandidateSampler:
    """The shared DFlash2/LiLiCorr candidate walk and realized proposal cache."""

    def __init__(
        self, max_num_reqs: int, num_steps: int, top_k: int, device: torch.device
    ):
        self.num_steps = num_steps
        self.top_k = top_k
        self.scores = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.float32, device=device
        )
        self.cached_candidate_ids = torch.zeros(
            self.scores.shape, dtype=torch.int64, device=device
        )

    def sample(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        use_fp64: bool,
    ) -> None:
        candidate_ids = candidate_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        block_k = triton.next_power_of_2(self.top_k)
        _selector_walk_kernel[(num_reqs,)](
            scores.contiguous(),
            candidate_ids.contiguous(),
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=draft_logits is not None,
            USE_FP64=use_fp64,
            num_warps=1,
        )

        if draft_logits is not None:
            self._cache_draft_logits(
                candidate_ids,
                num_reqs * self.num_steps,
                idx_mapping,
                draft_logits,
            )

    def _cache_draft_logits(
        self,
        candidate_ids: torch.Tensor,
        num_sample: int,
        idx_mapping: torch.Tensor,
        draft_logits: DraftLogitsCache,
    ) -> None:
        block_k = triton.next_power_of_2(self.top_k)
        _cache_draft_logits_kernel[(num_sample,)](
            draft_logits.values,
            self.cached_candidate_ids,
            candidate_ids,
            self.scores,
            idx_mapping,
            draft_logits.row_mapping,
            draft_logits.values.stride(0),
            draft_logits.values.stride(1),
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )


# [draftopt] MUSE_DRAFT_SKIP_PAD=1: skip the context-row work (fc + K/V projection) for prefill rows whose drafter
# KV slots are null (unbacked) anyway: the DFlash sliding-window KV manager backs only the last
# `sliding_window + k * in_flight` positions of each step (vLLM's DFlashSlidingWindowManager), so a prefill
# chunk longer than that writes only its tail; with MUSE_DRAFT_TAIL=1 (scheduler hook, draftopt_hook.py) nothing
# below the prompt's own tail is backed. The rows skipped here are a conservative subset (2 blocks of margin) of
# the null rows: their K/V would have been dropped (PAD slot), so the drafter's cache is bit-identical.
_SKIP_PAD = os.environ.get("MUSE_DRAFT_SKIP_PAD", "0") == "1"
_PROMPT_TAIL = os.environ.get("MUSE_DRAFT_TAIL", "0") == "1"
_CHECK = os.environ.get("MUSE_DRAFT_SKIP_PAD_CHECK", "0") == "1"  # debug: verify skipped rows are PAD (syncs)
_log = logging.getLogger(__name__)


class DFlash2Speculator(DFlashSpeculator):
    _speculator_name = "DFlash2"
    _candidate_top_k_key = "selector_top_k"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        draft_config = self.draft_model_config.hf_config.dflash_config
        self.top_k = int(draft_config[self._candidate_top_k_key])
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs, self.num_speculative_steps, self.top_k, device
        )
        self._ctx_keep: list[tuple[int, int]] | None = None
        self._ctx_tail = 0
        if _SKIP_PAD:
            hf = self.draft_model_config.hf_config
            window = int((getattr(hf, "dflash_config", None) or {}).get("swa_window_size", 0)
                         or getattr(hf, "sliding_window", 0) or 0)
            layer_types = getattr(hf, "layer_types", None) or []
            if window and layer_types and all(t == "sliding_attention" for t in layer_types):
                in_flight = int(getattr(vllm_config, "max_concurrent_batches", 1) or 1)
                self._ctx_tail = window + self.num_speculative_steps * max(in_flight, 2)
            _log.warning("[draftopt] skip null-slot context rows: tail %d (prompt tail %s)",
                         self._ctx_tail, _PROMPT_TAIL)
        self.ctx_rows_skipped = 0

    def _context_keep_ranges(self, input_batch) -> list[tuple[int, int]] | None:
        """Row ranges of this step's context whose drafter KV can be backed; None = every row (stock)."""
        bs = self.block_tables.block_sizes[self.draft_kv_cache_group_id]
        margin = self._ctx_tail + 2 * bs
        qsl = input_batch.query_start_loc_np
        keep: list[tuple[int, int]] = []
        total = 0
        for i in range(input_batch.num_reqs):
            a, b = int(qsl[i]), int(qsl[i + 1])
            if b > a and input_batch.is_prefilling_np[i]:
                s = int(input_batch.num_computed_tokens_np[i])
                e = s + (b - a)
                first = e - margin  # stock DFlash manager: blocks below (e - tail) // bs are null
                if _PROMPT_TAIL:  # draftopt_hook: below the prompt's tail too (scheduler prefill_end >= P - 1)
                    first = max(first, int(input_batch.prefill_len_np[i]) - 1 - margin)
                first = max(first, 0) // bs * bs
                a += min(max(first - s, 0), b - a)
            if a < b:
                if keep and keep[-1][1] == a:
                    keep[-1] = (keep[-1][0], b)
                else:
                    keep.append((a, b))
                total += b - a
        if total == input_batch.num_tokens:
            return None
        self.ctx_rows_skipped += input_batch.num_tokens - total
        return keep

    def propose(self, input_batch, *args, dummy_run: bool = False, **kwargs):
        self._ctx_keep = None
        if self._ctx_tail and not dummy_run and input_batch.has_prefill:
            self._ctx_keep = self._context_keep_ranges(input_batch)
        try:
            return super().propose(input_batch, *args, dummy_run=dummy_run, **kwargs)
        finally:
            self._ctx_keep = None

    def _store_hidden_states(
        self,
        num_tokens: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_graph_tokens: int = 0,
    ) -> None:
        keep = self._ctx_keep
        if keep is None:
            return super()._store_hidden_states(
                num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens
            )
        # Graph rows are staged as stock (the FULL graph combines them); eager rows only where kept.
        start = 0
        if num_graph_tokens and self._aux_staging is not None:
            assert aux_hidden_states
            start = min(num_tokens, num_graph_tokens)
            torch.cat(
                [h[:start] for h in aux_hidden_states],
                dim=-1,
                out=self._aux_staging[:start],
            )
        for a, b in keep:
            a, b = max(a, start), min(b, num_tokens)
            if a >= b:
                continue
            if aux_hidden_states:
                hidden_states = self.model.combine_hidden_states(
                    torch.cat([h[a:b] for h in aux_hidden_states], dim=-1)
                )
            else:
                hidden_states = last_hidden_states[a:b]
            self.hidden_states[a:b].copy_(hidden_states)

    def _precompute_context_kv(
        self, start: int, end: int, dummy_run: bool = False
    ) -> None:
        keep = self._ctx_keep
        if keep is None or dummy_run:
            return super()._precompute_context_kv(start, end, dummy_run)
        if _CHECK:
            from vllm.v1.attention.backends.utils import PAD_SLOT_ID

            mask = torch.ones(end - start, dtype=torch.bool)
            for a, b in keep:
                a, b = max(a, start), min(b, end)
                if a < b:
                    mask[a - start : b - start] = False
            rows = torch.nonzero(mask).flatten() + start
            if rows.numel():
                slots = self._context_slot_mappings[:, rows.to(self.device)]
                bad = int((slots != PAD_SLOT_ID).sum())
                if bad:
                    _log.error("[draftopt] SKIP_PAD_CHECK: %d skipped context rows have a backed slot", bad)
                else:
                    _log.warning("[draftopt] SKIP_PAD_CHECK ok: %d rows skipped, all PAD", rows.numel())
        for a, b in keep:
            a, b = max(a, start), min(b, end)
            if a < b:
                super()._precompute_context_kv(a, b, dummy_run)

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # fp32 so the walk and the rejection that checks it read the same
        # distribution; -inf because the cache kernel writes only the K
        # candidates.
        return torch.float32, -float("inf")

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        model_output = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        candidate_ids, scores = self._prepare_candidates(model_output, num_reqs)
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.draft_tokens,
            self.draft_logits,
            self.use_fp64_gumbel,
        )
        if self.enable_adaptive_verification:
            num_sample = num_reqs * self.num_speculative_steps
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )

    def _prepare_candidates(self, model_output, num_reqs):
        num_sample = num_reqs * self.num_speculative_steps
        hidden_states = model_output[self.sample_indices[:num_sample]].view(
            num_reqs, self.num_speculative_steps, -1
        )
        candidate_ids, unary_logits = self.model.compute_candidates(
            hidden_states.flatten(0, 1)
        )
        candidate_ids = candidate_ids.view(
            num_reqs, self.num_speculative_steps, self.top_k
        )
        scores = self._score_candidates(
            candidate_ids, unary_logits.view_as(candidate_ids), hidden_states
        )
        return candidate_ids, scores

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_reqs = candidate_ids.shape[0]
        anchor_token_ids = self.input_buffers.input_ids[
            : num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        return self.model.model.candidate_selector(
            candidate_ids, unary_logits, hidden_states, anchor_token_ids
        )
