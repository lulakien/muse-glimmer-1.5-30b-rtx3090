#!/usr/bin/env python3
"""CPU test, no GPU touched (the device query is stubbed as an RTX 3090). Needs torch, triton and jinja2:
  CUDA_VISIBLE_DEVICES= PYTHONPATH=<parent of the humming package> python3 test_tiles.py"""
import copy
import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from sweep import ROWS, grid, misfit, pick

# a table made of real candidates, loaded through the .pth hook like in the container
table = {"6656x2048": [[0, 8, grid(6656, 2048, 8)["dp2_128x128_w64x32_st3"]],
                       [8, 16, grid(6656, 2048, 16)["dp2_128x128_w64x32_st3"]]],
         "19968x6656": [[32, 48, grid(19968, 6656, 48)["dp1_256x64_w32x32_st3"]]]}
f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
json.dump(table, f)
f.close()
os.environ.update(MUSE_TILES="1", MUSE_TILES_TABLE=f.name)
import muse_tiles_hook  # noqa: F401
import humming.device as D

DEV = types.SimpleNamespace(
    index=0, name="GeForce RTX 3090", is_ppu=False, sm_count=82, max_threads_per_block=1024, max_threads_per_sm=1536,
    max_registers_per_sm=65536, sm_major=8, sm_minor=6, sm_version=86, l2_cache_size=6 << 20, max_smem_size=100 * 1024,
    memory_clock_khz=9751000, memory_bus_width=384, memory_bandwidth_gbps=936.0,
    tensorcore_tops={"float16": 142.0, "bfloat16": 142.0, "int8": 285.0})
D.DeviceInfo._get_value = lambda self: DEV
from humming.config import LayerConfig
from humming.tune.base import DeviceHeuristics
from humming.tune.sm8x import Sm86Heuristics
import muse_tiles

os.unlink(f.name)


def lc(n, k, **kw):
    return LayerConfig(**{**dict(
        sm_version=86, shape_n=n, shape_k=k, b_dtype="uint4", a_dtype="float16", c_dtype="float16", bs_dtype="float16",
        input_quant_mode="none", weight_scale_group_size=256, weight_scale_type="group", weight_scale_2_type="none",
        use_int_weight_scale=False, use_fused_e8m0_scale=False, has_zero_point=True, is_fp_zero_point=True), **kw})


def at(configs, m):
    hit = [c for lo, hi, c in configs if lo < m <= hi]
    assert len(hit) == 1, (m, len(hit))
    return hit[0]


stock = lambda l, **kw: DeviceHeuristics.get_configs.__func__(Sm86Heuristics, l, **kw)
assert Sm86Heuristics.get_configs.__func__ is not DeviceHeuristics.get_configs.__func__, "hook did not run"
SHAPES = [(19968, 6656), (6656, 9984), (6656, 2048), (2304, 6656), (101120, 6656)]
for n, k in SHAPES:
    new, old, rows = Sm86Heuristics.get_configs(lc(n, k)), stock(lc(n, k)), table.get(f"{n}x{k}", [])
    assert new[0][0] == 0 and new[-1][1] == 1 << 30 and all(a[1] == b[0] for a, b in zip(new, new[1:])), "gap"
    assert len(new) == len(old), "range count changed: cached graphs would fail"
    json.dumps(new)  # the sweep passes these lists' configs to humming as JSON
    for m in list(range(1, 200)) + [1024, 1365, 4096, 8192, 20000]:
        want = next((c for lo, hi, c in rows if lo < m <= hi), None)
        got = at(new, m)
        if want is None:
            assert got == at(old, m), (n, k, m)
        else:
            assert json.dumps(got) == json.dumps(want), (n, k, m)
# other layer types and modes keep humming's list
for l, kw in ((lc(6656, 2048, weight_scale_group_size=128), {}), (lc(6656, 2048), {"use_f16_accum": True}),
              (lc(6656, 2048), {"use_batch_invariant": True})):
    assert Sm86Heuristics.get_configs(l, **kw) == stock(l, **kw)
# the caller edits the configs it gets (raster_group_m): the table must not change
Sm86Heuristics.get_configs(lc(6656, 2048))[0][2]["num_stages"] = 99
assert at(Sm86Heuristics.get_configs(lc(6656, 2048)), 4)["num_stages"] == 3
# bad tables are refused; the shipped one loads
for bad in ([[0, 64]], [[0, 8], [4, 16]], [[8, 32]]):  # tile smaller than its rows; overlap; the same
    t = {"6656x2048": [[lo, hi, copy.deepcopy(table["6656x2048"][1][2])] for lo, hi in bad]}
    with tempfile.NamedTemporaryFile("w", suffix=".json") as g:
        json.dump(t, g)
        g.flush()
        try:
            muse_tiles.load(g.name)
        except ValueError:
            continue
        raise SystemExit(f"accepted {bad}")
# a table that merges two of humming's ranges changes the range count: refused
off = types.SimpleNamespace(Sm86Heuristics=type("H", (DeviceHeuristics,), {k: v for k, v in vars(Sm86Heuristics).items()
                                                                          if k != "get_configs"}))
muse_tiles.install(off, {(6656, 2048): [[0, 16, grid(6656, 2048, 16)["dp2_128x128_w64x32_st3"]]]})
try:
    off.Sm86Heuristics.get_configs(lc(6656, 2048))
except ValueError:
    pass
else:
    raise SystemExit("accepted a table that changes the range count")
# candidates: enough of them can run for every bucket; the shipped table holds only tiles that fit
for n, k in SHAPES[:3]:
    for bm in ROWS:
        c = grid(n, k, bm)
        ok = [a for a in c if misfit(lc(n, k), c[a]) is None]
        print(f"{n}x{k} bucket {bm}: {len(ok)}/{len(c)} fit")
        assert len(ok) >= 20
shipped = muse_tiles.load(os.path.join(HERE, "muse_tiles.json"))
for (n, k), rows in shipped.items():
    l = lc(n, k)
    assert len(muse_tiles.splice(stock(l), rows)) == len(stock(l)), (n, k)
    for lo, hi, c in rows:
        assert misfit(l, c) is None, (n, k, lo, hi)
# selection rules of sweep.py
r = lambda us, e=1.0, **c: {"humming": (us, e), **c}
def P(rows):
    with tempfile.TemporaryDirectory() as d:
        c = grid(6656, 2048, 8)
        names = dict(zip("ab", list(c)[:2]))
        rows = {m: {names.get(x, x): v for x, v in row.items()} for m, row in rows.items()}
        json.dump({"6656x2048:8": {"range": [0, 8], "rows": rows, "cfg": {names[x]: c[names[x]] for x in "ab"}}}, open(d + "/x.json", "w"))
        pick(d + "/t.json", [d + "/x.json"])
        t = json.load(open(d + "/t.json")).get("6656x2048")
        return t and next(x for x in "ab" if json.dumps(c[names[x]]) == json.dumps(t[0][2]))
assert P({4: r(100, a=(90, 1.0)), 8: r(100, a=(101, 1.0))}) is None  # slower at one row count
assert P({4: r(100, a=(99, 1.0)), 8: r(100, a=(99, 1.0))}) is None  # 1%: noise
assert P({4: r(100, a=(90, 1.0), b=(80, 1.1)), 8: r(100, a=(90, 1.0), b=(80, 1.0))}) == "a"  # b rounds worse
assert P({4: r(100, a=(90, 1.0), b=(80, 1.0)), 8: r(100, a=(90, 1.0), b=(85, 1.0))}) == "b"
print("ok")
