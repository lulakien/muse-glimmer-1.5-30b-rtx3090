"""[hostpf] Static per-call-site L2 prefetch for the TP2 host all-reduces (opt-in: MUSE_HOSTPF=1 and HOSTAR_PF_BLOCKS>0).

While a decode all-reduce waits on PCIe (~25 us), the SMs and HBM are idle. hostar's kernels can launch extra CTAs
that `prefetch.global.L2` up to two address ranges (patches/hostll l2_prefetch_role). Here those ranges are the
start of the weights of the GEMM that runs right after each all-reduce:
    target:  embed AR -> layer 0 qkv;  layer l o_proj AR -> layer l gate_up;  layer l down AR -> layer l+1 qkv
             (last layer: lm_head)
    drafter: embed AR -> layer 0 attention_conv projection;  o_proj AR -> mlp_conv projection;
             down AR -> layer l+1 attention_conv projection
Decode runs in CUDA graphs, so the addresses must be static per call site: the model forward (plain Python, called at
capture time; only the inner model is compiled) is wrapped to point a per-model table at the all-reduce counter, and
hostar asks this module (set_prefetch_provider) for the entry of each all-reduce as it is issued. The prefetch is a
hint: a wrong address only costs time, never results (the all-reduce math is untouched).

The model files are not replaced: muse_hostpf_hook (loaded by muse_hostpf.pth) calls install_target / install_drafter
when vLLM imports the model modules.
"""
import functools
import os
import sys

from vllm.logger import init_logger

logger = init_logger(__name__)

PF_BYTES = int(os.environ.get("MUSE_HOSTPF_BYTES", str(4 << 20)))  # bytes of each next weight to prefetch
PF_SCALE = os.environ.get("MUSE_HOSTPF_SCALE", "1") == "1"  # also the weight scales (second range)
PF_DRAFT = os.environ.get("MUSE_HOSTPF_DRAFT", "1") == "1"
PF_LMHEAD = os.environ.get("MUSE_HOSTPF_LMHEAD", "1") == "1"

_cur = None  # table of the forward being run (capture / eager), None outside
_idx = 0
_registered = False
_warned = set()


def _rng(mod, nbytes=None):
    """(ptr0, bytes0, ptr1, bytes1) for a linear's weight (+ scales), or None."""
    if mod is None:
        return None
    w = getattr(mod, "weight", None)
    if w is None or not hasattr(w, "data_ptr") or w.numel() <= 1 or not w.is_cuda:
        return None
    nb = w.numel() * w.element_size()
    r = [w.data_ptr(), min(nb, nbytes or PF_BYTES), 0, 0]
    s = getattr(mod, "weight_scale", None)
    if PF_SCALE and s is not None and hasattr(s, "data_ptr") and s.numel() > 1 and s.is_cuda:
        r[2], r[3] = s.data_ptr(), s.numel() * s.element_size()
    return tuple(r)


def _provider(x):
    global _idx
    if _cur is None:
        return None
    i = _idx
    _idx += 1
    return _cur[i] if i < len(_cur) else None


def _register():
    global _registered
    if _registered:
        return
    har = sys.modules.get("hostar")
    if har is None or not hasattr(har, "set_prefetch_provider"):
        return
    if getattr(har, "PF_BLOCKS", 0) <= 0:
        logger.warning("[hostpf] HOSTAR_PF_BLOCKS=0: prefetch tables are built but hostar ignores them")
    har.set_prefetch_provider(_provider)
    _registered = True
    logger.info("[hostpf] prefetch provider registered (%d MB per call site, scales %s, blocks %s, delay %s ns)",
                PF_BYTES >> 20, PF_SCALE, getattr(har, "PF_BLOCKS", "?"), getattr(har, "PF_DELAY_NS", "?"))


def _target_table(model):
    inner = model.model
    layers = list(inner.layers[inner.start_layer:inner.end_layer])
    t = [_rng(layers[0].self_attn.qkv_proj)]
    for i, layer in enumerate(layers):
        t.append(_rng(layer.mlp.gate_up_proj))
        if i + 1 < len(layers):
            t.append(_rng(layers[i + 1].self_attn.qkv_proj))
        else:
            t.append(_rng(getattr(model, "lm_head", None)) if PF_LMHEAD else None)
    return t


def _conv_proj(layer, name):
    conv = getattr(layer, name, None)
    return _rng(getattr(conv, "kernel_projection", None)) if conv is not None else None


def _draft_table(model):
    layers = list(model.model.layers)
    dflash2 = hasattr(layers[0], "attention_conv")
    first = (lambda L: _conv_proj(L, "attention_conv")) if dflash2 else (lambda L: _rng(L.self_attn.qkv_proj))
    mid = (lambda L: _conv_proj(L, "mlp_conv")) if dflash2 else (lambda L: _rng(L.mlp.gate_up_proj))
    t = [first(layers[0])]
    for i, layer in enumerate(layers):
        t.append(mid(layer))
        t.append(first(layers[i + 1]) if i + 1 < len(layers) else None)
    return t


def _wrap(cls, table_fn, tag):
    if getattr(cls.forward, "_muse_hostpf", False):
        return
    orig = cls.forward

    @functools.wraps(orig)
    def forward(self, *args, **kwargs):
        global _cur, _idx
        _register()
        table = self.__dict__.get("_muse_hostpf_table")
        if table is None:
            try:
                table = table_fn(self)
            except Exception:
                logger.exception("[hostpf] %s: cannot build the prefetch table; off for this model", tag)
                table = []
            self.__dict__["_muse_hostpf_table"] = table
            logger.info("[hostpf] %s: %d all-reduce call sites, %d with a prefetch target", tag, len(table),
                        sum(r is not None for r in table))
        prev = (_cur, _idx)
        _cur, _idx = table, 0
        try:
            return orig(self, *args, **kwargs)
        finally:
            n = _idx
            _cur, _idx = prev
            if n not in (0, len(table)) and tag not in _warned:
                _warned.add(tag)
                logger.warning("[hostpf] %s: forward issued %d host all-reduces, table has %d entries "
                               "(prefetch targets may be off by some call sites)", tag, n, len(table))

    forward._muse_hostpf = True
    cls.forward = forward
    logger.info("[hostpf] wrapped %s.forward", cls.__name__)


def install_target(module):
    _wrap(module.MuseGlimmerForCausalLM, _target_table, "target")


def install_drafter(module):
    if PF_DRAFT:
        _wrap(module.DFlashQwen3ForCausalLM, _draft_table, "drafter")
