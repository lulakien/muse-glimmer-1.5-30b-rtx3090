#!/bin/bash
# Fetch Meta's official Muse Glimmer 1.5 checkpoints at pinned revisions: INT4 QAD (15 GB) + INT4 drafter (1.7 GB).
# FETCH_BF16=1 also fetches the BF16 checkpoint (56 GB; only needed for the KL quality reference, notes/quality.md).
#   MODELS=~/data/models (target dir)   HF_TOKEN or HF_TOKEN_FILE (if the repos need a token)
set -u
TOKEN_FILE=${HF_TOKEN_FILE:-$HOME/ai/huggingface/token}
[ -z "${HF_TOKEN:-}" ] && [ -f "$TOKEN_FILE" ] && export HF_TOKEN=$(cat "$TOKEN_FILE")
export HF_HUB_DISABLE_XET=1
D=${MODELS:-$HOME/data/models}
get() { # repo rev dir
  for t in 1 2 3 4 5 6; do
    hf download "meta-models/$1" --revision "$2" --local-dir "$D/$3" >/dev/null 2>&1 && { echo "$(date +%T) ok $1"; return 0; }
    echo "$(date +%T) retry $t $1"; sleep 20
  done; echo "$(date +%T) FAILED $1"; return 1
}
get Muse-Glimmer-1.5-30B-INT4 a40eef960bfbb0afd41ced4ba1fc168f46d968bf muse-glimmer-1.5-30b-int4
get Muse-Glimmer-1.5-30B-INT4-assistant 1966a87abdb368b106ae19d1382667ecf6d0b928 muse-glimmer-1.5-30b-int4-assistant
[ "${FETCH_BF16:-0}" = 1 ] && get Muse-Glimmer-1.5-30B 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa muse-glimmer-1.5-30b-bf16
echo "$(date +%T) all done"
