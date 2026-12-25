# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import logging
import os

import numpy as np
import regex as re
import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs as _vllm_envs  # [draftopt]
from vllm.compilation.backends import set_model_tag
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

from .qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from .utils import maybe_prefix

# [draftopt] Muse Glimmer DFlash-2 drafter options (opt-in, drafter only: the target verifies every token, so
# target outputs are unchanged by construction; only proposals / acceptance can move).
#   MUSE_DRAFT_KPROJ   ""|int8|int8g256|int4|int4g128|int4g64  online humming quant of the grouped-conv
#                      kernel_projection (bf16 in Meta's QAT drafter, served as fp16 cuBLAS GEMMs)
#   MUSE_DRAFT_VOCAB   <.npy token order, most frequent first> trimmed draft vocabulary: the candidate head scores
#                      only the top MUSE_DRAFT_VOCAB_K (default 65536) ids + every added/special token
#                      (<order>_special.txt) through Meta's INT4 lm_head rows, TP-sharded; one all-gather
#   MUSE_DRAFT_FC_TP   1: fc (aux hidden states -> hidden) column-parallel + all-gather instead of replicated
#   MUSE_DRAFT_CTXKV   1: context K/V projected by one GEMM over the K/V rows only (stock runs every layer's
#                      full qkv_proj on the context rows and drops q, 2/3 of the work)
#   MUSE_DRAFT_RESID_DIV  16 (1 = stock): the residual stream runs at 1/16. In fp16 the MLP convolution's output passes
#                      65504 in layers 0 and 4 (~1.5% of the steps on agent text), which made the hidden state NaN: greedy
#                      drafts were just rejected, sampled ones passed the verifier. RMSNorm divides the factor out again
#                      (its eps is scaled along), so the function is the same.
_log = logging.getLogger(__name__)
_KPROJ = os.environ.get("MUSE_DRAFT_KPROJ", "").strip().lower()
_VOCAB = os.environ.get("MUSE_DRAFT_VOCAB", "").strip()
_VOCAB_K = int(os.environ.get("MUSE_DRAFT_VOCAB_K", "65536"))
_FC_TP = os.environ.get("MUSE_DRAFT_FC_TP", "0") == "1"
_CTXKV = os.environ.get("MUSE_DRAFT_CTXKV", "0") == "1"
_RESID_DIV = float(os.environ.get("MUSE_DRAFT_RESID_DIV", "16") or 1)
# the factor is a constant in the compiled graph: make it part of vLLM's compile-cache key, or a changed value loads the old graph
_vllm_envs.environment_variables.setdefault("MUSE_DRAFT_RESID_DIV", lambda: os.environ.get("MUSE_DRAFT_RESID_DIV", "16"))

_KPROJ_SCHEMAS = {
    "int8": {"dtype": "uint8", "group_size": 0, "has_zero_point": True, "is_fp_zero_point": True},
    "int8izp": {"dtype": "uint8", "group_size": 0, "has_zero_point": True, "is_fp_zero_point": False},
    "int8g256": {"dtype": "uint8", "group_size": 256, "has_zero_point": True, "is_fp_zero_point": True},
    "int4": {"dtype": "uint4", "group_size": 256, "has_zero_point": True, "is_fp_zero_point": True},
    "int4g128": {"dtype": "uint4", "group_size": 128, "has_zero_point": True, "is_fp_zero_point": True},
    "int4g64": {"dtype": "uint4", "group_size": 64, "has_zero_point": True, "is_fp_zero_point": True},
}


def _online_humming_config(spec: dict):
    """A quant config whose linear layers quantize their unquantized checkpoint weight at load time with humming's
    own RTN quantizer (HummingLinearMethod's online-quant path), in the given humming weight schema."""
    from vllm.model_executor.layers.quantization.humming import (
        HummingConfig,
        HummingLayerQuantizationConfig,
        HummingLinearMethod,
    )
    from vllm.utils import humming as _hm

    schema = _hm.BaseWeightSchema.from_config({"quant_method": "humming", **spec})
    layer_cfg = HummingLayerQuantizationConfig(weight_schema=schema, is_online_quant=True)

    class _OnlineHummingConfig(HummingConfig):
        def get_quant_method(self, layer, prefix):
            return HummingLinearMethod(layer_cfg) if isinstance(layer, LinearBase) else None

    return _OnlineHummingConfig(full_config={"quant_method": "humming", **spec})


_KPROJ_QCFG: list = []


def _kproj_quant_config(default):
    if not _KPROJ:
        return default
    if _KPROJ not in _KPROJ_SCHEMAS:
        raise ValueError(f"MUSE_DRAFT_KPROJ={_KPROJ!r}: one of {sorted(_KPROJ_SCHEMAS)}")
    if not _KPROJ_QCFG:
        _KPROJ_QCFG.append(_online_humming_config(_KPROJ_SCHEMAS[_KPROJ]))
        _log.warning("[draftopt] kernel_projection: online humming %s %s", _KPROJ, _KPROJ_SCHEMAS[_KPROJ])
    return _KPROJ_QCFG[0]


def _draft_vocab_ids(path: str, k: int, vocab: int, world: int) -> np.ndarray:
    """Ascending ids of the trimmed draft vocabulary: the top-k of the frequency order plus every added/special
    token, topped up with the next most frequent ids to a multiple of world * 256 rows (humming pads N to 256)."""
    order = np.load(path).astype(np.int64)
    order = order[(order >= 0) & (order < vocab)]
    keep = set(order[:k].tolist())
    side = os.path.splitext(path)[0] + "_special.txt"
    if os.path.exists(side):
        keep |= {int(t) for t in open(side).read().replace("\n", ",").split(",")
                 if t.strip() and 0 <= int(t) < vocab}
    nxt, fill = k, 0
    while len(keep) % (world * 256):
        if nxt < len(order):
            keep.add(int(order[nxt]))
            nxt += 1
        else:
            while fill in keep:
                fill += 1
            keep.add(fill)
    return np.array(sorted(keep), dtype=np.int64)


_CTX_KV_PARAM = re.compile(
    r"^layers\.(\d+)\.self_attn\.qkv_proj\.(weight|weight_scale|zero_point|bias)$"
)


@triton.jit
def _dflash2_grouped_conv_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    scale,  # [draftopt] MUSE_DRAFT_RESID_DIV
    NUM_CHANNELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
    ELEMENT_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0) // triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    col_block = tl.program_id(0) % triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
    channels = col_block * ELEMENT_BLOCK + tl.arange(0, ELEMENT_BLOCK)
    mask = channels < NUM_CHANNELS
    groups = channels // GROUP_SIZE
    position = row % BLOCK_SIZE

    delta_row = delta_ptr + row * delta_stride_row
    x_row = x_ptr + row * x_stride_row
    accumulator = (
        tl.load(base_ptr + channels, mask=mask, other=0.0).to(tl.float32)
        + tl.load(delta_row + groups, mask=mask, other=0.0).to(tl.float32)
    ) * tl.load(x_row + channels, mask=mask, other=0.0).to(tl.float32)

    for tap in tl.static_range(1, TAPS):
        tap_mask = mask & (position >= tap)
        coefficient = tl.load(
            base_ptr + tap * base_stride_tap + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32) + tl.load(
            delta_row + tap * delta_stride_tap + groups,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            x_ptr + (row - tap) * x_stride_row + channels,
            mask=tap_mask,
            other=0.0,
        ).to(tl.float32)
        accumulator += coefficient * x

    tl.store(
        output_ptr + row * output_stride_row + channels,
        accumulator * scale,
        mask=mask,
    )


CONV_BLOCK_OVERRIDE = 0  # [draftopt] rows per request of the running draft step; 0 = as compiled


def dflash2_grouped_conv_impl(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """DFlash2 grouped convolution adapted from LightSeek TokenSpeed PR #1399."""
    num_rows, num_channels = x.shape
    # [draftopt] MUSE_DRAFT_KWIDTH: the compiled drafter carries block_size as a constant, so the speculator overrides
    # it here, where the op runs (graph capture and eager steps).
    block_size = CONV_BLOCK_OVERRIDE or block_size
    output = torch.empty_like(x)
    if num_rows == 0:
        return output

    element_block = 1024 if num_rows >= 128 and num_channels % 1024 == 0 else 512
    grid = (num_rows * triton.cdiv(num_channels, element_block),)
    _dflash2_grouped_conv_kernel[grid](
        x,
        delta,
        base,
        output,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        scale,
        NUM_CHANNELS=num_channels,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=base.shape[0],
        ELEMENT_BLOCK=element_block,
        num_warps=4,
    )
    return output


def dflash2_grouped_conv_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    scale: float = 1.0,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="dflash2_grouped_conv",
    op_func=dflash2_grouped_conv_impl,
    fake_impl=dflash2_grouped_conv_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def dflash2_grouped_conv(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    scale: float = 1.0,
) -> torch.Tensor:
    return torch.ops.vllm.dflash2_grouped_conv(x, delta, base, block_size, group_size, scale)


def _grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    scale: float = 1.0,
) -> torch.Tensor:
    if hidden_states.is_cuda:
        return dflash2_grouped_conv(hidden_states, delta, base, block_size, group_size, scale)

    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output += coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return output.flatten(-2) * scale


class DFlashGroupedConv(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        block_size: int,
        params_dtype: torch.dtype,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}."
            )
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(
            torch.empty(2, taps, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            quant_config=_kproj_quant_config(quant_config),  # [draftopt] MUSE_DRAFT_KPROJ
            prefix=maybe_prefix(prefix, "kernel_projection"),
            return_bias=False,
        )

    def _convolve(
        self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        return _grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
            1.0 / _RESID_DIV if side == 1 else 1.0,  # side 1 is added to the residual stream
        )

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection(hidden_states).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden_states, coefficients[:, 0], 0), coefficients[:, 1]

    def finish(
        self, hidden_states: torch.Tensor, coefficients: torch.Tensor
    ) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, 1)


class DFlash2Qwen3DecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config,
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=prefix,
        )
        from vllm.v1.worker.gpu.spec_decode.dflash.config import (
            DFlashSpeculatorConfig,
        )

        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        speculator_config = speculative_config.speculator_config
        assert isinstance(speculator_config, DFlashSpeculatorConfig)
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(draft_config["conv_kernel_size"]),
            group_size=int(draft_config["conv_group_size"]),
            block_size=speculator_config.num_query_tokens,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=quant_config,
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )
        for norm in (self.input_layernorm, self.post_attention_layernorm):  # [draftopt] MUSE_DRAFT_RESID_DIV
            norm.variance_epsilon /= _RESID_DIV**2

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            if _RESID_DIV != 1:
                hidden_states = hidden_states * (1.0 / _RESID_DIV)
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return hidden_states, residual


@triton.jit
def _dflash2_score_edges_kernel(
    predecessor_ptr,
    successor_ptr,
    candidate_ptr,
    unary_ptr,
    hidden_ptr,
    anchor_ptr,
    output_ptr,
    anchor_stride,
    vocab_size,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    position = tl.program_id(0)
    req_idx = position // NUM_STEPS
    step = position % NUM_STEPS
    k = tl.arange(0, BLOCK_K)
    r = tl.arange(0, BLOCK_R)
    k_mask = k < TOP_K
    r_mask = r < RANK
    candidate_ids = tl.load(
        candidate_ptr + position * TOP_K + k, mask=k_mask, other=0
    ).to(tl.int64)
    if step == 0:
        # The predecessor for the first step is the anchor token.
        anchor = tl.load(anchor_ptr + req_idx * anchor_stride).to(tl.int64)
        anchor = tl.minimum(tl.maximum(0, anchor), vocab_size - 1)
        predecessor_ids = tl.zeros_like(candidate_ids) + anchor
    else:
        predecessor_ids = tl.load(
            candidate_ptr + (position - 1) * TOP_K + k, mask=k_mask, other=0
        ).to(tl.int64)

    unary = tl.load(unary_ptr + position * TOP_K + k, mask=k_mask, other=0.0)
    hidden = tl.load(hidden_ptr + position * RANK + r, mask=r_mask, other=0.0)
    mask = k_mask[:, None] & r_mask[None, :]
    predecessors = tl.load(
        predecessor_ptr + predecessor_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    successors = tl.load(
        successor_ptr + candidate_ids[:, None] * RANK + r[None, :],
        mask=mask,
        other=0.0,
    )
    weighted = predecessors.to(tl.float32) * hidden[None, :].to(tl.float32)
    edges = tl.dot(weighted.to(successors.dtype), tl.trans(successors))
    tl.store(
        output_ptr + (position * TOP_K + k[:, None]) * TOP_K + k[None, :],
        unary[None, :].to(tl.float32) + edges.to(tl.float32),
        mask=k_mask[:, None] & k_mask[None, :],
    )


def _score_edges_output(candidate_ids: torch.Tensor) -> torch.Tensor:
    num_reqs, steps, top_k = candidate_ids.shape
    return candidate_ids.new_empty((num_reqs, steps, top_k, top_k), dtype=torch.float32)


def dflash2_score_edges_impl(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    output = _score_edges_output(candidate_ids)
    num_reqs, steps, top_k = candidate_ids.shape
    if num_reqs * steps == 0:
        return output
    vocab_size, rank = predecessor_table.shape
    _dflash2_score_edges_kernel[(num_reqs * steps,)](
        predecessor_table,
        successor_table,
        candidate_ids.contiguous(),
        unary_logits.contiguous(),
        hidden.contiguous(),
        anchor_token_ids,
        output,
        anchor_token_ids.stride(0),
        vocab_size,
        NUM_STEPS=steps,
        TOP_K=top_k,
        RANK=rank,
        BLOCK_K=max(16, triton.next_power_of_2(top_k)),
        BLOCK_R=max(16, triton.next_power_of_2(rank)),
        num_warps=4,
    )
    return output


def dflash2_score_edges_fake(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> torch.Tensor:
    return _score_edges_output(candidate_ids)


direct_register_custom_op(
    op_name="dflash2_score_edges",
    op_func=dflash2_score_edges_impl,
    fake_impl=dflash2_score_edges_fake,
)


def _score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    if candidate_ids.is_cuda:
        return torch.ops.vllm.dflash2_score_edges(
            predecessor_table,
            successor_table,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
        )
    return _score_edges_reference(
        predecessor_table,
        successor_table,
        candidate_ids,
        unary_logits,
        hidden,
        anchor_token_ids,
        top_k,
    )


def _score_edges_reference(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    # A request still in chunked prefill anchors on its next prompt token, which
    # can lie past the draft vocabulary (an audio placeholder, say). Its draft is
    # discarded, so only keep the codebook lookup in range.
    anchor_token_ids = anchor_token_ids.clamp(0, predecessor_table.shape[0] - 1)
    successors = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits.float()[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )


@support_torch_compile
class CandidateSelector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        params_dtype: torch.dtype,
        prefix: str,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype), requires_grad=False
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype), requires_grad=False
        )
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "hidden_projection"),
            return_bias=False,
        )

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_projection(hidden_states)
        return _score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
            self.top_k,
        )


class DFlash2Qwen3Model(DFlashQwen3Model):
    decoder_layer_cls = DFlash2Qwen3DecoderLayer

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        draft_config = self.config.dflash_config
        self.input_embedding_scale = float(
            draft_config.get("input_embedding_scale", 1.0)
        )
        self.norm.variance_epsilon /= _RESID_DIV**2  # [draftopt] MUSE_DRAFT_RESID_DIV
        # Without its own tag the selector shares the draft head's compile cache.
        with set_model_tag("dflash2_candidate_selector"):
            self.candidate_selector = CandidateSelector(
                hidden_size=self.config.hidden_size,
                vocab_size=self.config.vocab_size,
                rank=int(draft_config["selector_rank"]),
                top_k=int(draft_config["selector_top_k"]),
                params_dtype=vllm_config.model_config.dtype,
                prefix=maybe_prefix(prefix, "candidate_selector"),
            )

        tp = get_tensor_model_parallel_world_size()
        if _FC_TP and self.use_aux_hidden_state and tp > 1:
            # [draftopt] MUSE_DRAFT_FC_TP: each rank computes its half of the output columns, then all-gather
            # (replicated fc reads the whole INT4 [6656, 33280] matrix on both GPUs every step / chunk).
            old = self.fc
            self.fc = ColumnParallelLinear(
                old.input_size,
                old.output_size,
                bias=False,
                gather_output=True,
                params_dtype=vllm_config.model_config.dtype,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "fc"),
                return_bias=False,
            )
            del old
            _log.warning("[draftopt] fc column-parallel over %d ranks + all-gather", tp)
        # Only layouts whose K/V rows are fully described by per-row tensors can be stacked: NVFP4 and similar formats
        # carry extra per-layer scales (weight_scale_2 / weight_global_scale) that _tee_context_kv does not copy.
        extra = {
            name
            for layer in self.layers
            for name, _ in layer.self_attn.qkv_proj.named_parameters()
        } - {"weight", "weight_scale", "zero_point", "bias"}
        if _CTXKV and extra:
            _log.warning(
                "[draftopt] MUSE_DRAFT_CTXKV off: this drafter's qkv_proj has %s", sorted(extra)
            )
        elif _CTXKV and self._context_kv_proj is None:
            # [draftopt] MUSE_DRAFT_CTXKV: the stock MXFP8 context-K/V projection, reused for humming: one GEMM over
            # every layer's (this rank's) K/V rows, loaded from the k_proj/v_proj tensors (_tee_context_kv).
            self._context_kv_proj = self._make_mxfp8_context_kv_proj(
                [layer.self_attn for layer in self.layers]
            )
            _log.warning("[draftopt] context K/V: one GEMM over the K/V rows only")

    def _tee_context_kv(self, weights):
        # [draftopt] stock matches weight|weight_scale|bias only (MXFP8); humming also has zero_point
        for name, weight in weights:
            mapped = self.hf_to_vllm_mapper._map_name_with_shard(name)
            if mapped is not None and mapped[1] in ("k", "v"):
                match = _CTX_KV_PARAM.match(mapped[0])
                if match is not None:
                    self._load_context_kv(int(match[1]), str(mapped[1]), match[2], weight)
            yield name, weight

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return super().embed_input_ids(input_ids) * self.input_embedding_scale


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    # The speculator this is a draft model of (see SpeculativeDraftModel).
    speculator_config_class = DFlash2SpeculatorConfig

    model_cls = DFlash2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        draft_config = self.config.dflash_config
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        # Candidates index the selector codebooks, which have the draft's
        # vocabulary; the target's vocabulary can be larger.
        self.candidate_logits_processor = LogitsProcessor(
            min(vllm_config.model_config.get_vocab_size(), self.config.vocab_size),
            scale=float(draft_config.get("output_multiplier", 1.0)),
            soft_cap=softcap if softcap > 0 else None,
        )
        # [draftopt] MUSE_DRAFT_VOCAB: trimmed candidate head (Meta's INT4 lm_head rows of the kept ids)
        self._dv_tp = get_tensor_model_parallel_world_size()
        self._dv_rank = get_tensor_model_parallel_rank()
        self._dv_target_dir = vllm_config.model_config.model
        self.draft_head = None
        if _VOCAB:
            vocab = self.candidate_logits_processor.org_vocab_size
            ids = _draft_vocab_ids(_VOCAB, _VOCAB_K, vocab, self._dv_tp)
            self._dv_ids_np = ids
            self.draft_head = ColumnParallelLinear(
                self.config.hidden_size,
                len(ids),
                bias=False,
                gather_output=False,
                params_dtype=vllm_config.model_config.dtype,
                quant_config=self.model.quant_config,
                prefix=maybe_prefix(prefix, "draft_head"),
                return_bias=False,
            )
            # torch.tensor follows the model-init device context (from_numpy would stay on the CPU)
            self.register_buffer(
                "draft_head_ids", torch.tensor(ids, dtype=torch.int64), persistent=False
            )
            _log.warning(
                "[draftopt] draft vocab: %d of %d ids (top %d + specials), %d rows per rank",
                len(ids), vocab, _VOCAB_K, len(ids) // self._dv_tp,
            )
        if (draft_config.get("output_multiplier", 1.0) != 1.0 or softcap > 0) and _VOCAB:
            raise ValueError("[draftopt] draft vocab assumes output_multiplier 1 and no softcap")

    def load_weights(self, weights):
        super().load_weights(weights)
        if self.draft_head is not None:
            self._load_draft_head()

    def _load_draft_head(self) -> None:
        """This rank's slice of the kept ids, read from the target checkpoint's packed INT4 lm_head (lmhead4):
        Meta's trained codes, scales and zero points, exactly the rows the full head would score."""
        from safetensors import safe_open

        root = self._dv_target_dir
        with open(os.path.join(root, "model.safetensors.index.json")) as fh:
            wmap = json.load(fh)["weight_map"]
        names = {p: wmap.get(f"lm_head.{p}") for p in ("weight", "weight_scale", "zero_point")}
        if None in names.values():
            raise ValueError(
                f"[draftopt] MUSE_DRAFT_VOCAB needs the packed INT4 lm_head (lmhead4 checkpoint) in {root}"
            )
        ids = self._dv_ids_np
        nl = len(ids) // self._dv_tp
        mine = ids[self._dv_rank * nl : (self._dv_rank + 1) * nl]
        lo, hi = int(mine[0]), int(mine[-1]) + 1
        sel = torch.from_numpy(mine - lo)
        for pname, fname in names.items():
            with safe_open(os.path.join(root, fname), "pt", device="cpu") as f:
                rows = f.get_slice(f"lm_head.{pname}")[lo:hi].index_select(0, sel)
            param = getattr(self.draft_head, pname)
            if tuple(param.shape) != tuple(rows.shape) or param.dtype != rows.dtype:
                raise ValueError(
                    f"[draftopt] draft_head.{pname} {tuple(param.shape)} {param.dtype} vs lm_head rows "
                    f"{tuple(rows.shape)} {rows.dtype}"
                )
            param.data.copy_(rows)
        self.draft_head_ids = self.draft_head_ids.to(self.draft_head.weight.device)

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.draft_head is None:
            return self.candidate_logits_processor.get_top_k_tokens(
                self.lm_head, hidden_states, self.model.candidate_selector.top_k
            )
        # [draftopt] trimmed vocab: local top-k over this rank's slice of the ascending kept ids, then ONE
        # all-gather of (value, index) pairs (fp32: indices < 2^24 are exact) and a top-k over the tp*k
        # pairs; rank order = id order, so ties resolve to the lowest id as over the full vocabulary.
        from vllm.model_executor.layers.logits_processor import _topk

        k = self.model.candidate_selector.top_k
        logits = self.draft_head(hidden_states)  # [M, rows_per_rank]
        values, idx = _topk(logits, k)
        idx = idx.to(torch.int64) + self._dv_rank * logits.shape[-1]
        if self._dv_tp > 1:
            m = values.shape[0]
            pairs = torch.cat([values.float(), idx.float()], dim=-1)
            pairs = tensor_model_parallel_all_gather(pairs, dim=-1).view(m, self._dv_tp, 2, k)
            values = pairs[:, :, 0].reshape(m, self._dv_tp * k).to(logits.dtype)
            idx = pairs[:, :, 1].reshape(m, self._dv_tp * k).to(torch.int64)
            values, sel = _topk(values, k)
            idx = idx.gather(-1, sel.to(torch.int64))
        return self.draft_head_ids[idx], values.float()


EntryClass = DFlash2Qwen3ForCausalLM
