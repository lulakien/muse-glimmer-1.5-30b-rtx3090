# Communication + target-logits gather (round 2, audit items 4 [all-reduce part] and 7)

Comms subagent, 2026-12-19. Cut short by the main agent (results wanted sooner): microbenchmarks done, **no server
A/B was run**. Overlays: `patches/hostar2` (superset of `patches/hostll/hostar.py`, list after hostll) and
`patches/lgreedy` (local greedy argmax). Both are opt-in; with their env defaults nothing changes.
Raw outputs: `results/comms/`.

## Audit claims checked (trace `results/profile/decode_df7_lmh4_rank0`, k=7)

- ~116 host all-reduces per verify step, not 114: 105 target (1 embedding + 2 x 52 layers) + 11 drafter
  (1 + 2 x 5), `hostar_kernel` 26.0 us average, ~3.0 ms/step. TRUE apart from the count.
- Messages are 8 x 6656 fp16 = 104 KB (k=7) and 11 x 6656 = 143 KB (k=10), above hostll's 16 KB LL cap. TRUE.
- hostar runs 4 CTAs x 256 threads by default. TRUE, and it is already the best setting (below).
- `l2_prefetch_role` / `HOSTAR_PF_BLOCKS` is there but unused for Muse. TRUE.
- Target logits: [8, 101024] fp16 = 1.6 MB per rank, gathered eagerly through the copy engines (5 D2H + 5 H2D
  pieces of 323 KB, ~0.195 ms) plus a 1.6 MB DtoD copy (10 us) and a reshape copy (10 us): ~0.22 ms on the critical
  path per step. The audit's 0.25-0.32 ms is in the right range.
- Note: `decode_ab.py` (and so `spec_sweep.sh`) forces `min_tokens`. min_tokens switches on logits processing (a
  logit-bias kernel that masks stop tokens), so any "greedy without full logits" path cannot trigger in that
  harness. `patches/lgreedy/bench_lgreedy.py speed` uses `ignore_eos` only.

## 1. All-reduce kernel: tuning and pipelining (no win)

### What limits it (`patches/hostar2/probe_pcie.py`)

SM-driven traffic to/from mapped pinned host memory. One 3090 alone and both at once give the same numbers, so
there is no shared bottleneck. Kernel time includes the launch:

| bytes | write only | read only | write + read at the same time (best CTA split) |
|---|---|---|---|
| 104 KB | 13.3 us | 12.3 us | 18.4 us |
| 208 KB | 21.5 us | 20.5 us | 30.7 us |
| 1 MB | 84 us (12.3 GB/s) | 83 us (12.6 GB/s) | 115 us (9.1 GB/s each way) |

The copy engines do 12.8-12.9 GB/s each way, concurrently. The raw hostar kernel at 104 KB (25.6-26.3 us) is
exactly a write followed by a read. SM writes and reads overlap only partly (not full duplex). So even a perfectly
pipelined all-reduce could save only ~5-7 us at 104 KB.

### Sweep (`patches/hostar2/test_pipe_sweep.py`, `results/comms/hostar_sweep_v1.txt`)

The sweep uses fp16 width 6656 and CUDA graphs. Each cell is 16 x (GEMM + all-reduce) minus 16 x GEMM, divided by
16, in us. Every config is bit-exact vs NCCL (torch.equal), plus aliasing, odd sizes, bf16/fp32 and a 3000-replay
mixed LL/raw/pipelined stress graph.

| config | 13 KB (LL) | 26 KB | 52 KB | 104 KB (k=7) | 143 KB (k=10) | 208 KB |
|---|---|---|---|---|---|---|
| raw 4 x 256 (current) | 8.06 | 12.42 | 19.33 | **26.30** | **32.45** | 42.24 |
| raw 8 x 256 / 16 x 256 / 8 x 512 / 16 x 128 / 32 x 128 / 4 x 1024 | 7.7-8.1 | 11.5-19.6 | 19.0-25.4 | 27.8-36.0 | 33.2-41.1 | 43.7-52.7 |
| pipelined v1, 4 CTAs, 1 sub-chunk per CTA | 7.7 | 12.5 | 16.6-17.2 | 25.9-26.2 | 32.8-33.9 | 41.2-42.0 |
| pipelined v1, 4 CTAs, 8 KB sub-chunks | | | 19.0 | 34.1 | 41.4 | 53.4 |
| pipelined v1, 4 CTAs, 2 KB sub-chunks | | | 37 | 60 | 80 | 107 |

- **Blocks/threads: keep 4 x 256.** Nothing in the sweep beats it at 104-208 KB.
- **Chunk pipelining (v1):** writer warps send sub-chunk j, fence, and publish a per-CTA counter, while reader warps
  consume it. Each extra sub-chunk costs ~2.6 us: the system-scope fence plus the flag round trip are serialized.
  With one sub-chunk it ties raw (52 KB: 16.6 vs 19.3 us is the only gain, and that size does not occur at k=7/10).
- Not measured (sweep cancelled): v2 (a flagger warp fences after `bar.arrive` from the writers, so writers never
  stall), v3 (staggered CTAs: each CTA writes after the previous one has issued its writes), and `fence.acq_rel.sys`
  instead of `membar.sys`. All three compile and sit behind `HOSTAR_PIPE=2|3|+10`. Untested: do not enable.
- The LL cap raised to 128 KB was already measured slower in round 1 (20.2 vs 19.3 ms/step). LL doubles PCIe bytes.

## 2. L2 prefetch of the next GEMM's weights (`MUSE_HOSTPF`, small and unvalidated)

`patches/hostar2/muse_hostpf.py` builds a static per-call-site table: embed AR -> L0 qkv; o_proj AR -> same-layer
gate_up; down AR -> next-layer qkv (last layer: lm_head); for the drafter, the conv kernel_projection that follows
each AR. It does this through an import hook (`muse_hostpf.pth` -> `muse_hostpf_hook.py`), which wraps
`MuseGlimmerForCausalLM.forward` and `DFlashQwen3ForCausalLM.forward`; no model file is replaced. hostar asks the
table for the entry of each all-reduce as it is issued (`set_prefetch_provider`). At capture time the addresses get
baked into the graph. The extra CTAs only issue `prefetch.global.L2` hints, so all-reduce results are untouched.

- Single GEMM after an L2 flush (`probe_l2pf.py`, M=8): prefetching or even fully warm L2 barely helps the humming
  GEMMs (qkv 14.3 -> 12.3-13.3 us, gate_up/down/o_proj within ~1 us; the timer step is 1 us). The small GEMMs are
  latency-bound, not DRAM-bound.
- 6-layer replica on 2 GPUs (`probe_arpf.py`: qkv, gate, o_proj -> AR -> gate_up, down -> AR, humming W4A16, CUDA
  graph, all-reduce outputs bit-identical): 16 prefetch CTAs, no delay, 2-5 MB + scales gives **-3.9 to -4.3 us per
  layer**. Base noise is about +-1 us per layer. Delays (1.5/4/10 us) and 32 CTAs were worse. If this holds in the
  server it is ~0.2 ms/step (52 layers), about 1%.
- To try: `OVERLAYS=hostar_ce,hostll,hostar2,lmhead4,embed4,pov` (hostar2 after hostll),
  `EXTRA_ENV=-e,MUSE_HOSTPF=1,-e,HOSTAR_PF_BLOCKS=16,-e,HOSTAR_PF_DELAY_NS=0,-e,MUSE_HOSTPF_BYTES=4194304`.
  Check the boot log for `[hostpf] target: 105 all-reduce call sites` / `drafter: 11` and for no "issued N host
  all-reduces" warning. Expect greedy_ref 8/8 identical (only timing changes).

## 3. Target logits: local greedy argmax (`patches/lgreedy`, exact at unit level, not server-tested)

`MUSE_LOCAL_GREEDY=1`. A wrapper on `GPUModelRunner.sample` (import hook, model runner v2) checks each step whether
the whole batch is greedy and nothing else reads the logits: no logprobs, no logits processing (penalties, bias,
min_tokens, bad words, thinking budget, custom processors), no grammar, no masked ids, no NaN counting, no sampling
mask, no trace replay, no watermark, plain rejection sampling. Every check uses replicated scheduler state, so both
ranks always take the same path.

For such a batch, each rank:
1. Computes its vocab shard through the model's own `compute_logits` with `_gather_logits` set to identity, so the
   same elementwise multiplier and softcap run on the same fp16 values.
2. Takes its first-index max, with NaN treated as -inf.
3. Host-all-gathers 16 bytes per row.
4. Hands the stock (rejection) sampler a full-width row that is -inf except for the two shard maxima at their
   global ids, with their exact values.

The stock argmax over that row returns the same token as over the full row: on a tie the lower id wins, which is
rank 0's. Rows with NaN logits are the only exception.

- `patches/lgreedy/test_lgreedy.py`: ALL OK. Checked through `greedy_argmax` (fp16 and fp32) and the stock
  `rejection_sample` (greedy accept/reject and bonus, 1-4 requests, k=7). Rows covered: ties inside a shard, across
  shards, at 4096/8192 block boundaries and at the shard boundary; +inf; all-equal rows; mostly -inf rows.
- Expected saving: ~0.2 ms/step, greedy batches only.
- **Never booted in a server.** End-to-end exactness is not demonstrated: `bench_lgreedy.py exact` compares, within
  one server, greedy without logprobs (fast path) against the same request with logprobs (stock path), plus seeded
  sampled and concurrent batches. Per the main agent: leave it out of the combined run until that passes.
- Sampled requests (even top_k <= 64) stay on the full gather. Exactness would need the post-top-k row reproduced
  bit for bit. fp16 ties at the top-k boundary can exceed any fixed candidate buffer, and the fallback would need a
  host sync. Not clean, so not done.

## Not done / next

- Server A/B for MUSE_HOSTPF and lgreedy (scripts ready: `/tmp/cx_session1.sh` pattern = spec_sweep +
  `bench_lgreedy.py speed|exact` + greedy_ref record/compare).
- hostar v2/v3 pipelining and acq_rel fences: implemented, unmeasured.
- A bigger lever outside comms: split the down_proj / o_proj GEMM by output columns and overlap the first half's
  all-reduce with the second half's GEMM (~10 us per down_proj AR). This needs model-file changes and a check that
  humming gives identical per-column results for the split shapes.
