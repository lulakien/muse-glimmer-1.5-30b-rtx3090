"""[tiles] Swap swept tile configs into humming's sm_86 tuning table for listed (shape_n, shape_k, rows) ranges.

humming resolves a GEMM's tile from DeviceHeuristics.get_configs(): a list of [lo, hi, config], used for lo < rows <= hi.
install() wraps that method: ranges in the table replace humming's, every other row count keeps humming's own config.
Table (MUSE_TILES_TABLE, written by sweep.py): {"<shape_n>x<shape_k>": [[lo, hi, config], ...]} with per-rank shapes.
An empty table changes nothing; a malformed one fails the boot. The number of ranges must stay humming's: vLLM's cached
compiled graphs assert the length of prepare_kernels' output, and the table is not part of their cache key."""
import copy
import json
import os
import sys

DECODE_ROWS = 96  # up to here one tile holds all rows; prefill entries start above
KEYS = {"block_shape", "warp_shape", "use_stream_k", "use_f16_accum", "num_sms", "num_stages", "num_ctas_per_sm",
        "output_chunk_rows", "use_pdl", "mma_type", "raster_group_m"}


def load(path):
    with open(path) as f:
        raw = json.load(f)
    table = {}
    for key, rows in raw.items():
        n, k = map(int, key.split("x"))
        rows, last = sorted(rows, key=lambda r: r[0]), 0
        for lo, hi, c in rows:
            if not last <= lo < hi or set(c) != KEYS or c["use_f16_accum"] or (lo < DECODE_ROWS and c["block_shape"][0] < hi):
                raise ValueError(f"[tiles] bad entry {key} ({lo},{hi}] {c}")
            last = hi
        table[n, k] = [[lo, hi, {a: tuple(b) if isinstance(b, list) else b for a, b in c.items()}] for lo, hi, c in rows]
    return table


def splice(base, rows):
    """base: contiguous [lo, hi, config]; rows: sorted, disjoint replacements."""
    out = [[lo, hi, copy.deepcopy(c)] for lo, hi, c in rows]
    for lo, hi, c in base:
        for rlo, rhi, _ in rows:
            if rhi <= lo or rlo >= hi:
                continue
            if rlo > lo:
                out.append([lo, rlo, copy.deepcopy(c)])
            lo = max(lo, rhi)
        if lo < hi:
            out.append([lo, hi, copy.deepcopy(c)])
    return sorted(out, key=lambda r: r[0])


def _ours(lc, f16_accum, batch_invariant, gemm_type):
    """Only the layer type that was swept: W4A16 fp16, group size 256, fp zero point, dense, fp32 accumulation."""
    return (lc.sm_version == 86 and not lc.num_experts and not f16_accum and not batch_invariant
            and getattr(gemm_type, "value", gemm_type) == "dense" and str(lc.a_dtype) == "float16"
            and str(lc.b_dtype) == "uint4" and lc.weight_scale_group_size == 256 and lc.is_fp_zero_point)


def install(module, table=None):
    """module: humming.tune.sm8x"""
    if table is None:
        table = load(os.environ.get("MUSE_TILES_TABLE") or os.path.join(os.path.dirname(__file__), "muse_tiles.json"))
    if not table:
        print("[tiles] empty table: humming's own tiles everywhere", file=sys.stderr, flush=True)
        return
    cls = module.Sm86Heuristics
    orig = cls.get_configs.__func__

    def get_configs(c, layer_config, use_f16_accum=False, use_batch_invariant=False, gemm_type="dense", **kw):
        if gemm_type != "dense":
            kw["gemm_type"] = gemm_type  # else: humming's own default (GemmType.DENSE)
        base = orig(c, layer_config, use_f16_accum=use_f16_accum, use_batch_invariant=use_batch_invariant, **kw)
        if not _ours(layer_config, use_f16_accum, use_batch_invariant, gemm_type):
            return base
        rows = table.get((layer_config.shape_n, layer_config.shape_k))
        if not rows:  # the drafter's shapes, or a GPU count that was never swept
            print(f"[tiles] {layer_config.shape_n}x{layer_config.shape_k}: not swept, humming's own tiles", file=sys.stderr,
                  flush=True)
            return base
        out = splice(base, rows)
        if len(out) != len(base):
            raise ValueError(f"[tiles] {layer_config.shape_n}x{layer_config.shape_k}: {len(out)} ranges, humming has "
                             f"{len(base)}; use humming's own range limits (cached graphs assert this count)")
        print(f"[tiles] {layer_config.shape_n}x{layer_config.shape_k}: " + ", ".join(
            f"({lo},{hi}] {t['block_shape']}" for lo, hi, t in rows), file=sys.stderr, flush=True)
        return out

    cls.get_configs = classmethod(get_configs)
