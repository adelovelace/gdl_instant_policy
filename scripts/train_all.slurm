#!/bin/bash
# Train all four variants SEQUENTIALLY inside ONE job on a single GPU.
#
#   sbatch scripts/train_all.slurm                 # 20k steps each (default)
#   STEPS=30000 sbatch scripts/train_all.slurm
#
# Why one job rather than four:
#   This account has MaxJobs=1, so four jobs would serialise anyway - but each
#   would re-enter the queue and wait for a free GPU first. On this cluster
#   that wait was estimated at ~1 day, so four jobs could cost days of idling.
#   Inside one allocation the GPU is held for the whole window and the next
#   variant starts the instant the previous one exits.
#
# Partition facts, measured 2026-12-02 (not assumed):
#   gpu-max  REJECTS 1-GPU jobs (QOSMinGRES requires >= 2 GPUs)
#   batch    NOT PERMITTED for this account (AllowAccounts=batch_group);
#            `sbatch --test-only` wrongly approves it - it skips account ACLs
#   testbed  1 GPU, 2 days, 32 GB cap, starts immediately (short tests)
#   gpu      1 GPU, 2 days, 128 GB, starts ~next day   <- used here
#   gpu-dev  1 GPU, 4 days, but ~7 days of queue       <- not worth the wait
#SBATCH --job-name=ip-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/gdl_instant_policy}"
mkdir -p logs checkpoints

source "$HOME/ip-env/bin/activate"
export PYTHONPATH="$PWD:$PWD/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1   # otherwise progress is invisible for hours

# Measured on an A100 with bf16, 120-step runs (scripts/benchmark_gpu.slurm):
#   baseline / collision (history_len=1): 1.56 it/s
#   history  / full      (history_len=4): 1.36 it/s
# 50k steps => 8.9 h + 8.9 h + 10.2 h + 10.2 h = ~38 h, inside the 48 h window.
# The budget is sized for the SLOWEST variant on purpose: every variant must
# complete the same number of steps, or the study compares training budgets
# instead of architectures.
STEPS=${STEPS:-50000}
DATA_DIR=${DATA_DIR:-data/pd}
JOB=${SLURM_JOB_ID:-local}

# /home is NFS at 88% and shared with heavy MD jobs; a 76 MB dataset stages to
# node-local scratch in ~1 s and is then read without contention. (The 5.3 GB
# venv is NOT staged: ~50k small files make that NFS-latency-bound and it had
# not finished after 25 minutes. The ~180 s torch import is paid per process
# and is negligible over hours.)
STAGE="${SCRATCH:-/tmp/$USER-$JOB}"
mkdir -p "$STAGE/ck"
cp "${DATA_DIR}"/pd_vanilla.npz "${DATA_DIR}"/pd_collision.npz "$STAGE/" 2>/dev/null
echo "staged datasets to $STAGE"

VARIANTS=(baseline history collision full)
DATASETS=(pd_vanilla pd_vanilla pd_collision pd_collision)

echo "host $(hostname)  job $JOB  steps $STEPS  started $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Fair share of the wall clock. Without this a slow first variant would eat the
# window and the last variant would never run at all - the worst outcome, since
# an incomplete 2x2 cannot be analysed. Each variant gets an equal slice of the
# time actually remaining, and `timeout` stops it at the boundary. Checkpoints
# are written periodically, so a variant cut short still leaves usable weights
# and train.py --resume can extend it later.
END_TS=$(( $(date +%s) + $(squeue -h -j "$JOB" -o %L 2>/dev/null \
          | awk -F- '{d=0; t=$1; if (NF==2) {d=$1; t=$2}; split(t,a,":");
                      n=split(t,a,":");
                      if (n==3) s=a[1]*3600+a[2]*60+a[3];
                      else if (n==2) s=a[1]*60+a[2]; else s=a[1];
                      print d*86400+s}') ))
# Fall back to 47 h if squeue could not be parsed.
[ "$END_TS" -gt "$(date +%s)" ] 2>/dev/null || END_TS=$(( $(date +%s) + 47*3600 ))
# Keep 20 min at the end for the checkpoint summary.
END_TS=$(( END_TS - 1200 ))

status=()
for i in 0 1 2 3; do
    V=${VARIANTS[$i]}
    D=${DATASETS[$i]}
    left=$(( END_TS - $(date +%s) ))
    remaining=$(( 4 - i ))
    budget=$(( left / remaining ))
    if [ "$budget" -lt 300 ]; then
        echo "[$(date +%T)] $V: SKIPPED, only ${left}s left"
        status+=("$V:skipped")
        continue
    fi
    echo "[$(date +%T)] $V -> GPU, budget ${budget}s ($((budget/3600))h$(((budget%3600)/60))m)"

    # --resume automatically if this variant already has a checkpoint, so a
    # re-submitted job continues instead of starting over.
    RESUME=""
    if [ -f "checkpoints/$V/model.pt" ]; then
        mkdir -p "$STAGE/ck/$V"
        cp -f "checkpoints/$V/model.pt" "$STAGE/ck/$V/model.pt"
        RESUME="--resume $STAGE/ck/$V/model.pt"
    fi

    # Checkpoints are ~1.7 GB (weights + AdamW state). Writing those to NFS
    # every save would stall training, so they are written to scratch and
    # copied back to $HOME after each variant - scratch is deleted when the
    # job ends, so a copy that never happened would mean losing the run.
    timeout "${budget}s" python3 -u train.py \
        --variant "$V" \
        --data "$STAGE/${D}.npz" \
        --steps "$STEPS" \
        --device cuda --amp \
        --val-every 1000 --val-batches 16 --save-every 2000 \
        --out "$STAGE/ck" \
        $RESUME \
        > "logs/${V}_${JOB}.log" 2>&1
    rc=$?
    if [ -f "$STAGE/ck/$V/model.pt" ]; then
        mkdir -p "checkpoints/$V"
        cp -f "$STAGE/ck/$V/model.pt" "checkpoints/$V/model.pt" \
            && echo "  $V: checkpoint copied to checkpoints/$V/model.pt"
        cp -f "$STAGE/ck/$V/log.jsonl" "checkpoints/$V/log.jsonl" 2>/dev/null
    fi
    # 124 = hit its time budget, which is an expected outcome, not a failure:
    # the checkpoint is still there. Anything else is a real error, and the
    # remaining variants still run so one bug cannot destroy the whole study.
    case $rc in
        0)   echo "[$(date +%T)] $V: done";        status+=("$V:ok") ;;
        124) echo "[$(date +%T)] $V: time budget"; status+=("$V:timeout") ;;
        *)   echo "[$(date +%T)] $V: FAILED rc=$rc (see logs/${V}_${JOB}.log)"
             tail -5 "logs/${V}_${JOB}.log"
             status+=("$V:failed rc=$rc") ;;
    esac
done

echo "=== summary ==="
printf '  %s\n' "${status[@]}"
for V in "${VARIANTS[@]}"; do
    python3 -u -c "
import torch
try:
    ck = torch.load('checkpoints/$V/model.pt', map_location='cpu', weights_only=True)
    print('  $V: step', ck['step'], '|', len(ck['state_dict']), 'tensors')
except Exception as e:
    print('  $V: no usable checkpoint:', type(e).__name__)
"
done
echo "finished $(date -Is)"
