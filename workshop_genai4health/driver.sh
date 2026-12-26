#!/bin/bash
# Keeps rerun.py jobs chained on debug (1:29 each) until the state dir holds
# DONE. Run detached on the login node:
#   setsid nohup bash workshop_genai4health/driver.sh > $STATE/driver.log 2>&1 &
# Debug takes 2 submitted jobs per user, so it keeps at most 2 of its own
# submitted (fewer while other debug jobs of the user are in the queue), each
# new one after the newest with --dependency=afterany. Three jobs in a row
# that end within 10 minutes stop it (FAILED in the state dir).
cd "$(dirname "$0")/.." || exit 1
PLAN=${PLAN:-workshop_genai4health/plan.json}
STATE=${STATE:-$SCRATCH/meditronfo/workshop_rerun}
NAME=pr-rerun
mkdir -p "$STATE"
mkdir -p logs
ulimit -c 0
fails=0
seen=""
while [ ! -f "$STATE/DONE" ]; do
    # jobs of ours that have finished since the last pass
    for j in $(sacct -n -X -u "$USER" --name="$NAME" -S now-2days -s CD,F,TO,CA,NF,OOM -o JobID | tr -d ' '); do
        case " $seen " in *" $j "*) continue ;; esac
        seen="$seen $j"
        el=$(sacct -n -X -j "$j" -o ElapsedRaw | tr -d ' ')
        st=$(sacct -n -X -j "$j" -o State | tr -d ' ')
        echo "$(date +%F\ %T) job $j ended $st after ${el}s"
        if [ "${el:-0}" -lt 600 ]; then fails=$((fails + 1)); else fails=0; fi
        if [ "$fails" -ge 3 ]; then
            echo "$(date +%F\ %T) three short jobs in a row; stopping" | tee "$STATE/FAILED"
            exit 1
        fi
    done
    mine=$(squeue -h -u "$USER" -n "$NAME" -o %i | sort -n)
    ndebug=$(squeue -h -u "$USER" -p debug | wc -l)
    nmine=$(echo "$mine" | grep -c .)
    if [ "$ndebug" -lt 2 ] && [ "$nmine" -lt 2 ]; then
        last=$(echo "$mine" | tail -1)
        dep=()
        [ -n "$last" ] && dep=(--dependency="afterany:$last")
        out=$(sbatch -p debug --time=01:29:00 --job-name="$NAME" "${dep[@]}" \
            new_launch.sh --requirements none workshop_genai4health/rerun.py \
            --plan "$PLAN" --state-dir "$STATE" 2>&1 | grep -o 'Submitted batch job [0-9]*')
        echo "$(date +%F\ %T) $out ${dep[*]}"
    fi
    sleep 60
done
echo "$(date +%F\ %T) DONE"
