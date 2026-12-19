#!/usr/bin/env python3
"""Offline greedy_ref comparison of two `greedy_ref.py record` files: gref_cmp.py REF.json CUR.json"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench"))
import greedy_ref as G  # noqa: E402

ref, cur = (json.load(open(p)) for p in sys.argv[1:3])
c = G.compare(cur["prompts"], ref)
o = c["overall"]
fd = [p.get("first_divergence") for p in c["prompts"].values()]
print(f"identical {o['identical_prompts']}/{o['prompts']}  match {o['exact_match_rate']:.4f}  "
      f"mean|dlp| {o['mean_abs_dlogprob']:.5f}  first divergence {fd}")
