#!/usr/bin/env bash
# Keep W&B current for a variant that is training WITHOUT live W&B logging.
#
# The first variant of job 38822 started before W&B support existed, so its
# metrics only reach log.jsonl on node-local scratch. This loop copies that
# log out of the running job's scratch and replays the new points into the
# same W&B run, every SYNC_EVERY seconds, until the job ends.
#
# backfill_wandb.py is idempotent (deterministic run id + last-step marker),
# so repeated passes append rather than duplicate.
#
#   nohup ./scripts/wandb_sync_loop.sh 38822 baseline > logs/wbsync.log 2>&1 &
set -uo pipefail
JOB=${1:?usage: wandb_sync_loop.sh <jobid> <variant> [more variants...]}
shift
VARIANTS=("$@")
[ ${#VARIANTS[@]} -eq 0 ] && VARIANTS=(baseline)
SYNC_EVERY=${SYNC_EVERY:-600}

cd "$(dirname "$0")/.."
source "$HOME/ip-env/bin/activate"

while true; do
    state=$(squeue -j "$JOB" -h -o %T 2>/dev/null)
    for V in "${VARIANTS[@]}"; do
        src="/scratch/$USER/$JOB/ck/$V/log.jsonl"
        dst="checkpoints/$V/log.jsonl"
        mkdir -p "checkpoints/$V"
        # --overlap joins the running allocation instead of queueing a new job,
        # which matters because this account may only have one job at a time.
        srun --jobid="$JOB" --overlap --mem=1G cp "$src" "$dst" 2>/dev/null
        [ -s "$dst" ] || continue
        python3 scripts/backfill_wandb.py --log "$dst" --variant "$V" --job "$JOB" \
            2>&1 | grep -E "pushed|no records" | sed "s/^/[$(date +%H:%M) $V] /"
    done
    [ -z "$state" ] && { echo "job $JOB finished; final sync done"; break; }
    sleep "$SYNC_EVERY"
done
