#!/bin/bash
# Download the HealthBench files the scripts read (not in git) from OpenAI's public bucket, where compute nodes
# may not reach it (run it on a login node). Skips files already there. MIT (simple-evals).
#   oss_eval_full.jsonl   HealthBench, all 5,000 conversations
#   meta_eval.jsonl       the meta-evaluation set of meta_eval_judges.py (29,511 rows, 136 MB)
# usage: bash fetch_data.sh [DATA_DIR]      (default: $HEALTHBENCH_DATA_DIR or data/healthbench/ in the repo)
set -euo pipefail
D=${1:-${HEALTHBENCH_DATA_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/healthbench}}
B=https://openaipublic.blob.core.windows.net/simple-evals
mkdir -p "$D"

get() {  # get <file> <sha256> <command writing the file to stdout>
    local f=$D/$1 sum=$2; shift 2
    [ -s "$f" ] && return 0
    echo "fetching $f"
    "$@" > "$f.part"
    echo "$sum  $f.part" | sha256sum -c --quiet - || { echo "$f: checksum mismatch" >&2; rm -f "$f.part"; exit 1; }
    mv "$f.part" "$f"
}

get oss_eval_full.jsonl e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f \
    curl -sSfL "$B/healthbench/2025-05-07-06-14-12_oss_eval.jsonl"
get meta_eval.jsonl 6a343ed3fcb6f28353c2c6c157ae30ddf2db874c947b27ba474ad54da9c5dbac \
    curl -sSfL "$B/healthbench/2025-05-07-06-14-12_oss_meta_eval.jsonl"
