"""[sampdraft] Sharpened sampled drafts for DFlash-2 (loaded by sampdraft.pth; no-op without its env switches).

Stock: the drafter proposes its argmax, so at temperature 1 a draft is accepted with the target's probability of that one
token. With DRAFT_SAMPLE=block (serve.sh: draft_sample_method=probabilistic + rejection_sample_method=block) the drafts are
sampled from the drafter's top-16 distribution q and verified as a block against p/q (Sun et al. 2024, arXiv 2403.10444).
This hook multiplies the drafter's edge scores by 1/MUSE_DRAFT_TEMP_SCALE before the candidate walk. The walk samples from
them AND stores them as the q that the verifier reads, so any scale > 0 keeps the output distribution; it only moves the
acceptance. The argmax does not change: requests with temperature 0 get the same drafts and the same verification.

  MUSE_DRAFT_TEMP_SCALE   q is taken at temperature x this value, e.g. 0.4 (empty or 1 = off)
  MUSE_DRAFT_RANKLOG      debug: <path>.rank<r> gets checksums of every step's drafts, scores and last tokens. The files of
                          the two GPUs must be equal. Syncs the GPU every step: never leave it on, never time with it.
"""
import os
import sys

_SCALE = float(os.environ.get("MUSE_DRAFT_TEMP_SCALE") or 1.0)
_RANKLOG = os.environ.get("MUSE_DRAFT_RANKLOG", "")
_TARGET = "vllm.v1.worker.gpu.spec_decode.dflash2.speculator"

if not _SCALE > 0:
    raise ValueError(f"MUSE_DRAFT_TEMP_SCALE must be > 0, got {_SCALE}")


def install(mod, scale=_SCALE, ranklog=_RANKLOG):
    import logging

    cls = mod.DFlash2Speculator
    log = logging.getLogger("vllm.sampdraft")

    if scale != 1.0:
        init, prepare = cls.__init__, cls._prepare_candidates

        def __init__(self, *a, **kw):
            init(self, *a, **kw)
            if self.use_draft_logits:
                log.warning("[sampdraft] drafts sampled at temperature x %g", scale)
            else:
                log.warning("[sampdraft] drafts are greedy, MUSE_DRAFT_TEMP_SCALE is ignored: set DRAFT_SAMPLE=block")

        def _prepare_candidates(self, *a, **kw):  # recorded in the drafter's CUDA graphs; scores are fp32
            candidate_ids, scores = prepare(self, *a, **kw)
            return candidate_ids, scores * (1.0 / scale) if self.use_draft_logits else scores

        cls.__init__, cls._prepare_candidates = __init__, _prepare_candidates

    if ranklog:
        import zlib

        propose, out = cls.propose, []

        def crc(t):
            return f"{zlib.crc32(t.detach().contiguous().cpu().numpy().tobytes()):08x}"

        def logged(self, input_batch, *args, dummy_run=False, **kw):
            drafts = propose(self, input_batch, *args, dummy_run=dummy_run, **kw)
            k = kw.get("num_speculative_tokens")
            if dummy_run or k == 0:
                return drafts
            if not out:
                from vllm.distributed.parallel_state import get_tp_group

                out.append(open(f"{ranklog}.rank{get_tp_group().rank_in_group}", "w", buffering=1))
            n, k = input_batch.num_reqs, k or self.num_speculative_steps
            scores = self.candidate_sampler.scores.flatten()[: n * k * self.top_k]
            # args: attn_metadata, slot_mappings, hidden, aux_hidden, num_sampled, num_rejected, last_sampled, ...
            last = args[6][input_batch.idx_mapping[:n]]
            out[0].write(f"{n} {k} drafts {crc(drafts[:, :k])} scores {crc(scores)} sampled {crc(args[4][:n])} "
                         f"last {crc(last)}\n")
            return drafts

        cls.propose = logged


if _SCALE != 1.0 or _RANKLOG:
    import importlib.abc
    import importlib.util

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            sys.meta_path.remove(self)  # one-shot; the regular finders locate the module
            spec = importlib.util.find_spec(name)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                install(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
