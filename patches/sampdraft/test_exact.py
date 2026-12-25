#!/usr/bin/env python3
"""[sampdraft] Is the output distribution of sampled drafts + block verification the target's? Toy target: a Markov chain over
6 tokens (with zeros, like top-p); toy drafter: 4 candidates per step whose scores depend on the previous draft (as DFlash-2).

  test_exact.py --cpu        exact enumeration of the rules as written in vLLM's kernels + a check of the hook (numpy, 1 s)
  patches/sampdraft/run_test.sh   vLLM's own CandidateSampler + rejection_sample on one GPU, 1M requests per case:
                             chi-square of the first token and of the first 3 tokens jointly, and the mean number of accepted
                             drafts against the enumeration. The case "WRONG" hides the scaling from the verifier and must fail.
"""
import itertools
import math
import sys

import numpy as np

A, C, K = 6, 4, 3                       # active tokens, candidates per step, drafts
rng = np.random.default_rng(7)
P = rng.dirichlet(np.full(A, 0.5), size=(K + 1, A))      # target P[step, previous token, token]
P[P < 0.02] = 0
P /= P.sum(-1, keepdims=True)
CAND = np.stack([rng.choice(A, C, replace=False) for _ in range(K)])          # [step, C]
SCORES = np.zeros((K, C, C))                                                  # [step, previous candidate, candidate]
for i in range(K):
    for a in range(C):
        prev = CAND[i - 1][a] if i else 0
        SCORES[i, a] = np.log(P[i, prev, CAND[i]] + 0.03) + 0.6 * rng.standard_normal(C)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def dense_q(scale):
    q = np.zeros((K, C, A))
    for i in range(K):
        q[i][:, CAND[i]] = softmax(SCORES[i] / scale)
    return q


def chain(step, prev, n):
    """Target's joint distribution of n tokens from `step` on, given the previous token."""
    if n == 0:
        return np.ones(())
    return np.stack([P[step, prev, x] * chain(step + 1, x, n - 1) for x in range(A)])


def enumerate_block(scale, k, verifier_scale=None):
    """Joint distribution of the first k + 1 output tokens, and E[accepted drafts], over all draft paths."""
    q, qv = dense_q(scale), dense_q(verifier_scale or scale)
    J, mean = np.zeros((A,) * (k + 1)), 0.0
    for path in itertools.product(range(C), repeat=k):
        x = [CAND[i][c] for i, c in enumerate(path)]
        row = [0, *path[:-1]]                       # row of q used at each step
        prev = [0, *x]
        w = np.prod([q[i, row[i], x[i]] for i in range(k)])
        p = [1.0]                                   # p[i]: joint ratio after i drafts, capped at 1 at every step
        for i in range(k):
            p.append(min(p[-1] * P[i, prev[i], x[i]] / qv[i, row[i], x[i]], 1.0))
        res = [np.maximum(p[i] * P[i, prev[i]] - qv[i, row[i]], 0) for i in range(k)]      # residual after i drafts
        h = [1.0]
        for i in range(1, k):
            d = res[i].sum() + 1 - p[i]
            h.append(res[i].sum() / d if d > 0 else 1.0)
        h.append(p[k])
        stay = 1.0                                  # accepted length = the largest i with u_i <= h_i
        for t in range(k, -1, -1):
            pt, stay = w * stay * h[t], stay * (1 - h[t])
            if pt <= 0:
                continue
            nxt = P[k, prev[k]] if t == k else res[t] / res[t].sum()
            mean += pt * t
            J[tuple(x[:t])] += pt * np.stack([nxt[y] * chain(t + 1, y, k - t) for y in range(A)])
    return J, mean


def cpu():
    print("max |output - target| over the joint distribution of all tokens of a step; mean accepted drafts of 3")
    for scale in (1.0, 0.6, 0.4, 0.1):
        J, m = enumerate_block(scale, K)
        err = abs(J - chain(0, 0, K + 1)).max()
        print(f"  scale {scale}: {err:.1e}  accepted {m:.3f}")
        assert err < 1e-12
    J, _ = enumerate_block(0.4, K, verifier_scale=1.0)
    bad = abs(J.sum((1, 2, 3)) - P[0, 0]).sum() / 2
    print(f"  scale 0.4 hidden from the verifier: first token off by {bad:.3f} total variation (must be > 0)")
    assert bad > 0.01
    # the hook, on a stand-in for the speculator class
    import os
    from types import SimpleNamespace
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sampdraft

    class Spec:
        def __init__(self, use):
            self.use_draft_logits = use

        def _prepare_candidates(self, scores):
            return "ids", scores

    sampdraft.install(SimpleNamespace(DFlash2Speculator=Spec), scale=0.4, ranklog="")
    x = np.array([1.0, -2.0])
    assert np.allclose(Spec(True)._prepare_candidates(x)[1], x / 0.4) and Spec(False)._prepare_candidates(x)[1] is x
    print("cpu checks ok")


def chi2_p(obs, exp):
    """p-value (Wilson-Hilferty); cells expecting < 10 are pooled. Tokens the target cannot produce give p = 0."""
    if obs[exp <= 0].sum() > 0:
        return 0.0
    big = exp >= 10
    o, e = obs[big].astype(float), exp[big]
    if exp[~big].sum() > 0:
        o, e = np.append(o, obs[~big].sum()), np.append(e, exp[~big].sum())
    x, df = ((o - e) ** 2 / e).sum(), len(e) - 1
    z = ((x / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 0.5 * math.erfc(z / math.sqrt(2))


def empty_residual():
    """The target has one token left, q of that token rounds to 1, and the walk still drew another one (probability ~5e-7):
    max(p - q, 0) is zero everywhere. The answer must be the target's token, not whatever argmax returns for all -inf."""
    import torch
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    dev, V, R, k = "cuda", 20000, 64, 7
    bad = {}
    for good_tok in (5, 9000, 19999):
        for mask in (True, False):
            cache = DraftLogitsCache(R, k, V, dtype=torch.float32, fill=-float("inf"), device=dev)
            cand = (torch.arange(16, device=dev) * 1201 + good_tok) % V
            cache.values[:, :, cand] = (21.0 - torch.arange(16, device=dev) * 0.3) / 0.6
            cache.values[:, :, good_tok] = 30.0 / 0.6
            target = torch.full((R * (k + 1), V), float("-inf"), device=dev)
            target[:, good_tok] = 30.0
            x = torch.full((R, k + 1), good_tok, device=dev, dtype=torch.int64)
            x[:, 4] = cand[1]                                            # draft 4 (step 3) is the improbable one
            req = torch.arange(R, device=dev)
            n = k + 1
            out, num = rejection_sample(target, cache, x.flatten(), torch.arange(R + 1, device=dev, dtype=torch.int32) * n,
                                        torch.arange(R * n, device=dev), req, req.repeat_interleave(n),
                                        torch.arange(n, device=dev, dtype=torch.int32).repeat(R), torch.ones(R, device=dev),
                                        torch.arange(R, device=dev), k, use_block_verification=True,
                                        skip_masked_vocab_blocks=mask)
            valid = torch.arange(out.shape[1], device=dev) < num[:, None]
            bad[good_tok, mask] = int(((out != good_tok) & valid).sum())
    print("empty residual: wrong tokens per case", bad, "ok" if not any(bad.values()) else "FAIL")
    return not any(bad.values())


def gpu(total):
    import torch
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    dev, V, R = "cuda", 20000, 1024                                     # 3 vocabulary blocks, requests per call
    ids = torch.tensor([3, 1023, 1024, 8191, 8192, 19999], device=dev)  # on block borders
    logP = torch.tensor(np.log(np.maximum(P, 1e-300)), dtype=torch.float32, device=dev)
    logP[torch.tensor(P == 0, device=dev)] = float("-inf")
    Pt = torch.tensor(P, dtype=torch.float32, device=dev)
    cand = ids[torch.tensor(CAND, device=dev)].expand(R, K, C).contiguous()
    stale = ids[torch.tensor((CAND + 1) % A, device=dev)].expand(R, K, C).contiguous()  # an earlier step's candidates
    gen = torch.Generator(dev).manual_seed(1)
    req = torch.arange(R, device=dev)
    ok = empty_residual()

    def case(name, scale, temp, k, block=True, wrong=False, greedy=0, narrow=False):
        """greedy: the first `greedy` requests run at temperature 0 and must return the target's argmax chain.
        narrow: the walk itself runs with k < K steps, as draftopt's MUSE_DRAFT_KWIDTH does."""
        nonlocal ok
        cache = DraftLogitsCache(R, K, V, dtype=torch.float32, fill=-float("inf"), device=dev)
        walker = CandidateSampler(R, K, C, torch.device(dev))
        # the walk and the verifier divide by the temperature: scores x temp give the enumerated q at any temperature
        scores = (torch.tensor(SCORES, dtype=torch.float32, device=dev) * temp / scale).expand(R, K, C, C).contiguous()
        temps = torch.full((R,), temp, device=dev)
        temps[:greedy] = 0
        n, w = k + 1, k if narrow else K
        target = torch.full((R * n, V), float("-inf"), device=dev)
        local = torch.arange(n, device=dev, dtype=torch.int32).repeat(R)
        cu = torch.arange(R + 1, device=dev, dtype=torch.int32) * n
        joint, acc, acc2, m = torch.zeros(A ** 3, device=dev, dtype=torch.int64), 0.0, 0.0, 0
        for _ in range(max(1, total // (R - greedy))):
            seeds = torch.randint(-2 ** 62, 2 ** 62, (R,), device=dev, generator=gen)
            base = torch.randint(0, 250000, (R,), device=dev, generator=gen)
            drafts = torch.zeros(R, K, dtype=torch.int64, device=dev)
            pos = base[:, None] + torch.arange(K + 1, device=dev)
            # as in the server, the cache still holds the previous step's candidates; the walk must clear them
            walker.num_steps = K
            walker.sample(stale, scores, R, (pos[:, :K] + 1).flatten(), req.repeat_interleave(K), temps, seeds, drafts,
                          cache, False)
            walker.num_steps = w
            walker.sample(cand[:, :w], scores[:, :w], R, (pos[:, :w] + 1).flatten(), req.repeat_interleave(w), temps,
                          seeds, drafts, cache, False)
            if wrong:
                cache.values.mul_(scale)
            x = torch.searchsorted(ids, drafts[:, :k].contiguous())
            prev = torch.cat([torch.zeros(R, 1, dtype=torch.int64, device=dev), x], 1)
            target[:, ids] = logP[torch.arange(n, device=dev), prev].view(R * n, A)
            inputs = torch.cat([torch.zeros(R, 1, dtype=torch.int64, device=dev), drafts[:, :k]], 1).flatten()
            out, num = rejection_sample(target, cache, inputs, cu, pos[:, :n].flatten(), req, req.repeat_interleave(n),
                                        local, temps, seeds, K, use_block_verification=block,
                                        skip_masked_vocab_blocks=True)       # as the server does with top_p / top_k
            num = num.long()
            tok = torch.searchsorted(ids, out[:, :n].clamp(0, V - 1).contiguous()).clamp(max=A - 1)
            valid = torch.arange(n, device=dev) < num[:, None]
            ok_ids = (ids[tok] == out[:, :n]) | ~valid
            if not bool(ok_ids.all()):
                print(name, "FAIL: a token outside the active set"); ok = False
                return
            if greedy:
                want, p = [], torch.zeros(greedy, dtype=torch.int64, device=dev)
                for i in range(n):
                    p = Pt[i][p].argmax(-1)
                    want.append(p)
                if not bool(((tok[:greedy] == torch.stack(want, 1)) | ~valid[:greedy]).all()):
                    print(name, "FAIL: temperature 0 left the argmax chain"); ok = False
                    return
            for i in range(1, 3):                                       # finish the first 3 tokens from the target
                drawn = torch.multinomial(Pt[i][tok[:, i - 1]], 1, generator=gen)[:, 0]
                tok[:, i] = torch.where(num > i, tok[:, i], drawn)
            t, a = tok[greedy:], (num[greedy:] - 1).double()
            joint += torch.bincount((t[:, 0] * A + t[:, 1]) * A + t[:, 2], minlength=A ** 3)
            acc, acc2, m = acc + a.sum().item(), acc2 + (a * a).sum().item(), m + len(a)
        obs = joint.cpu().numpy()
        p3 = chi2_p(obs, chain(0, 0, 3).ravel() * m)
        p1 = chi2_p(obs.reshape(A, -1).sum(1), P[0, 0] * m)
        mean, line = acc / m, ""
        good = min(p1, p3) > 1e-4
        if block and not wrong:
            want = enumerate_block(scale, k)[1]
            z = (mean - want) / math.sqrt(max(acc2 / m - mean ** 2, 1e-12) / m)
            line, good = f" (enumeration {want:.4f}, z {z:+.1f})", good and abs(z) < 4.5
        if wrong:
            good = min(p1, p3) < 1e-6
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {name}: n={m} p(first token)={p1:.2g} p(first 3)={p3:.2g} "
              f"accepted {mean:.4f}{line}", flush=True)

    with torch.inference_mode():
        case("scale 0.4, T 1.0", 0.4, 1.0, K)
        case("scale 0.6, T 1.0", 0.6, 1.0, K)
        case("scale 0.4, T 0.7", 0.4, 0.7, K)
        case("scale 1.0, T 1.0", 1.0, 1.0, K)
        case("scale 0.4, 2 of 3 drafts verified", 0.4, 1.0, 2)
        case("scale 0.4, drafter run with 2 of 3 steps", 0.4, 1.0, 2, narrow=True)
        case("scale 0.4, 128 of 1024 requests at T 0", 0.4, 1.0, K, greedy=128)
        case("scale 0.4, standard verification", 0.4, 1.0, K, block=False)
        case("WRONG: scale 0.4 hidden from the verifier (must be detected)", 0.4, 1.0, K, wrong=True)
    print("ALL OK" if ok else "FAILED")
    sys.exit(not ok)


if __name__ == "__main__":
    cpu()
    if "--cpu" not in sys.argv:
        gpu(int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000)
