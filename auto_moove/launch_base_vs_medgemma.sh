#!/bin/bash
# auto_moove/launch_base_vs_medgemma.sh
#
# Table tab:wtl_base_medgemma: the bases against MedGemma on AutoMOOVE (unanimous-576),
# Gemma-3-27B-IT vs MedGemma and Apertus-70B-Instruct vs MedGemma, next to the
# paper's MeditronFO vs MedGemma pairs. Judge time only: every answer is in the
# cache of the paper's runs (same flags as launch_automoove.sh), so the logs must
# show "Full cache hit" for both models.
#
# Run from the repo root after launch_automoove.sh, e.g. in the background: on the
# debug partition (the default, ~10 min per job), which takes 2 submitted jobs per
# user, it submits one at a time as slots free:
#   nohup bash auto_moove/launch_base_vs_medgemma.sh > logs/base_vs_medgemma.submit.log 2>&1 &
# Job names as arguments submit only those (e.g. the Muse ones after the rest).
# Muse-Glimmer-30B, tab:wtl's third judge, needs the vLLM 0.30 container, which
# goes to sbatch with a copy of new_launch.sh without its own --environment
# (as in launch_automoove.sh).
# PART=preemptable: submits every job at once (--requeue), each with its own copy
# of the answer caches it reads, since the shelve cache is single-writer and
# parallel jobs would open the same one.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

HF=swiss-ai
MG=google/medgemma-27b-text-it
CACHE=$SCRATCH/meditronfo/auto_moove_cache
OUT=auto_moove/results/unanimous576_nosys

job() {  # job <name> <model1> <judge> [container toml]
    [ ${#ONLY[@]} -eq 0 ] || [[ " ${ONLY[*]} " == *" $1 "* ]] || return 0
    local name=$1
    local script=new_launch.sh envopt=()
    if [ -n "${4:-}" ]; then
        envopt=(--environment="$4"); script=$(mktemp -p .)
        grep -v '^#SBATCH --environment' new_launch.sh > "$script"
    fi
    local root=$CACHE part=(-p debug --time=01:25:00) m
    if [ "${PART:-debug}" = preemptable ]; then
        part=(-p preemptable --requeue --time=04:00:00)
        root=$CACHE.$name; mkdir -p "$root"
        for m in "$2" "$MG"; do
            m=$(sed 's/[^A-Za-z0-9._-]/_/g' <<< "$m"); cp -r "$CACHE/$m" "$root/"
        done
    else
        while [ "$(squeue -h -u "$USER" -p debug | wc -l)" -ge 2 ]; do sleep 60; done
    fi
    AUTO_MOOVE_CACHE_ROOT=$root sbatch --parsable "${part[@]}" -J "$name" "${envopt[@]}" \
        --output="logs/R-$name.%j.err" --error="logs/R-$name.%j.err" \
        "$script" --requirements none auto_moove/auto_moove.py \
        --input data/moove/moove_eval_unanimous_576.jsonl --output "$OUT" \
        --temperature 0.7 \
        --max-new-tokens 8192 --max-model-len 16384 --judge-max-model-len 32768 \
        --bidirectional --judge-utilization 0.5 \
        --model1 "$2" --model2 "$MG" --rubric winner --scoring logprob --judge "$3"
    echo " <- $name"
    [ "$script" = new_launch.sh ] || rm -f "$script"
    [ "${PART:-debug}" = preemptable ] || sleep 60  # let squeue see it before the next slot check
}

ONLY=("$@")
MUSE=$PWD/container/vllm_030.toml
job u-gemmait-mg-win   google/gemma-3-27b-it           google/gemma-4-31B-it
job u-70binst-mg-win   "$HF/Apertus-70B-Instruct-2509" google/gemma-4-31B-it
job u-gemmait-mg-winq  google/gemma-3-27b-it           Qwen/Qwen3.8-27B
job u-70binst-mg-winq  "$HF/Apertus-70B-Instruct-2509" Qwen/Qwen3.8-27B
job u-gemmait-mg-winm  google/gemma-3-27b-it           meta-models/Muse-Glimmer-30B "$MUSE"
job u-70binst-mg-winm  "$HF/Apertus-70B-Instruct-2509" meta-models/Muse-Glimmer-30B "$MUSE"
