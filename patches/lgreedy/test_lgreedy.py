"""[lgreedy] Standalone check (one GPU, no server): the sparse logits built from per-shard maxima give the same greedy
tokens as the full logits, through (1) vLLM's greedy_argmax and (2) the stock spec-decode rejection_sample (greedy
rows: accept/reject + bonus), on random fp16 rows with forced ties inside a shard, across shards and at vocab-block
boundaries, and +-inf entries.

  flock /tmp/qwen4-gpu.lock docker run --rm --gpus '"device=0"' -v $PWD/patches/lgreedy:/lg \
    -e PYTHONPATH=/lg --entrypoint python3 $IMAGE /lg/test_lgreedy.py
"""
import sys

import torch

sys.path.insert(0, "/lg")
import muse_lgreedy as M  # noqa: E402
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample  # noqa: E402

V, TP = 202048, 2
SH = V // TP


def sparse_from_full(full):
    rows = full.shape[0]
    cands = []
    for r in range(TP):
        loc = full[:, r * SH:(r + 1) * SH].contiguous()
        idx = M._first_argmax(loc)
        val = loc.gather(1, idx[:, None])[:, 0].float()
        cands.append((val, (idx + r * SH).float()))
    out = torch.full((rows, V), float("-inf"), dtype=full.dtype, device=full.device)
    ids = torch.stack([c[1] for c in cands], 1).long()
    vals = torch.stack([c[0] for c in cands], 1).to(full.dtype)
    out.scatter_(1, ids, vals)
    return out


def make_rows(n, gen):
    x = (torch.randn((n, V), generator=gen) * 3).to(torch.float16)
    for i in range(n):
        kind = i % 8
        top = float(x[i].max()) + 1.0
        if kind == 1:  # tie inside shard 0
            x[i, 1000] = top; x[i, 50000] = top
        elif kind == 2:  # tie across shards
            x[i, 70000] = top; x[i, SH + 10] = top
        elif kind == 3:  # max only in shard 1, tie inside shard 1 across an 8192/4096 block boundary
            x[i, SH + 8191] = top; x[i, SH + 8192] = top
        elif kind == 4:  # tie at the shard boundary
            x[i, SH - 1] = top; x[i, SH] = top
        elif kind == 5:  # +inf in shard 1
            x[i, SH + 5] = float("inf")
        elif kind == 6:  # everything equal (first index wins)
            x[i] = 0.5
        elif kind == 7:  # -inf heavy row
            x[i, : V - 3] = float("-inf"); x[i, V - 2] = 1.0
    return x.cuda()


def main():
    gen = torch.Generator().manual_seed(0)
    fails = 0
    # (1) greedy_argmax (fp16 -> torch path; also fp32 -> Triton path)
    for dt in (torch.float16, torch.float32):
        full = make_rows(64, gen).to(dt)
        sp = sparse_from_full(full)
        a, b = greedy_argmax(full), greedy_argmax(sp)
        ok = torch.equal(a, b)
        fails += not ok
        print(f"greedy_argmax {dt}: {'OK' if ok else 'MISMATCH'} ({int((a != b).sum())} rows differ)")
    # (2) rejection_sample, greedy requests, k = 7 drafts (8 logits per request)
    k = 7
    for trial in range(20):
        nreq = 1 + trial % 4
        full = make_rows(nreq * (k + 1), gen)
        tgt = greedy_argmax(full)
        draft = tgt.clone()
        # drafts: accept a random prefix, then a wrong token (or all accepted)
        for r in range(nreq):
            cut = int(torch.randint(0, k + 1, (1,), generator=gen))
            for j in range(k):
                pos = r * (k + 1) + j
                if j >= cut:
                    draft[pos] = (tgt[pos] + 1 + j) % V
        # draft_sampled[i] is the input token at logits row i: row 0 of a request is the last sampled token, rows
        # 1..k are the drafts, and row j verifies draft j+1 (rejection kernel reads draft_sampled[start + j + 1])
        draft_sampled = torch.empty(nreq * (k + 1), dtype=torch.int64, device="cuda")
        for r in range(nreq):
            draft_sampled[r * (k + 1)] = 7
            draft_sampled[r * (k + 1) + 1: (r + 1) * (k + 1)] = draft[r * (k + 1): r * (k + 1) + k]
        cu = torch.arange(0, (nreq + 1) * (k + 1), k + 1, dtype=torch.int32, device="cuda")
        idx_mapping = torch.arange(nreq, dtype=torch.int32, device="cuda")
        exp_idx = idx_mapping.repeat_interleave(k + 1)
        exp_pos = torch.arange(k + 1, dtype=torch.int32, device="cuda").repeat(nreq)
        pos = (100 + exp_pos).to(torch.int64)
        temp = torch.zeros(16, dtype=torch.float32, device="cuda")
        seed = torch.arange(16, dtype=torch.int64, device="cuda")
        outs = []
        for logits in (full, sparse_from_full(full)):
            s, n = rejection_sample(logits, None, draft_sampled, cu, pos, idx_mapping, exp_idx, exp_pos, temp, seed,
                                    k)
            torch.cuda.synchronize()
            outs.append((s.clone(), n.clone()))
        ok = torch.equal(outs[0][1], outs[1][1])
        for r in range(nreq):
            nn = int(outs[0][1][r])
            ok = ok and torch.equal(outs[0][0][r, :nn], outs[1][0][r, :nn])
        fails += not ok
        if not ok or trial < 3:
            print(f"rejection_sample trial {trial} nreq {nreq}: {'OK' if ok else 'MISMATCH'} "
                  f"num_sampled {outs[0][1].tolist()} vs {outs[1][1].tolist()}")
    print("ALL OK" if fails == 0 else f"FAILURES: {fails}")


if __name__ == "__main__":
    main()
