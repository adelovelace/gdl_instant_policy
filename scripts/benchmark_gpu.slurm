#!/bin/bash
# Short single-GPU benchmark that also diagnoses I/O.
#
# The first attempt sat at 0% GPU for 10 minutes with the Python process stuck
# in nfs_wait_bit_killable: /home is NFS, 88% full, and shared with heavy MD
# jobs. The compute was never the bottleneck - the filesystem was. So this run
# stages the dataset onto node-local $SCRATCH and times every phase, to show
# where the time actually goes before a 48 h job commits to it.
#SBATCH --job-name=ip-bench
#SBATCH --partition=testbed
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=00:45:00
#SBATCH --output=logs/bench_%j.out
#SBATCH --error=logs/bench_%j.err

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/gdl_instant_policy}"
mkdir -p logs
export PYTHONUNBUFFERED=1

# Which variant to time. history/full encode HISTORY_LEN local graphs per
# sample instead of 1, so they are slower - and since every variant must run
# the SAME number of steps for the comparison to hold, the step budget has to
# be sized for the slowest one, measured rather than assumed.
BVARIANT=${BVARIANT:-baseline}
BDATA=${BDATA:-pd_vanilla}
STAGE="${SCRATCH:-/tmp/$USER-$SLURM_JOB_ID}"
mkdir -p "$STAGE"
echo "node $(hostname)   scratch $STAGE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Importing torch from the NFS venv costs ~180 s (5.3 GB: 1.6 GB torch +
# 2.7 GB CUDA libs, on a contended mount). Staging the venv to scratch was
# tried and ABANDONED: it is ~50k small files, so the copy is bound by per-file
# NFS latency, not bandwidth, and had not finished after 25 minutes. The
# dataset, by contrast, is one 76 MB file and stages in 1 s.
# For a multi-hour job a 180 s one-off import is negligible, so it is simply
# paid. Optimising it would need a single-file image (squashfs/tar) built once.
t0=$(date +%s)
ta=$t0
source "$HOME/ip-env/bin/activate"
export PYTHONPATH="$PWD:$PWD/src:${PYTHONPATH:-}"
python3 -u -c "import torch; print('torch', torch.__version__, 'cuda avail', torch.cuda.is_available())"
echo "[phase] import torch from NFS venv: $(( $(date +%s) - ta ))s"

t1=$(date +%s)
cp "data/pd/${BDATA}.npz" "$STAGE/"
echo "[phase] stage 76MB dataset NFS -> scratch: $(( $(date +%s) - t1 ))s"

python3 -u - <<'PY'
import os, time
import numpy as np
stage = os.environ.get("SCRATCH") or "/tmp"
for label, path in (("NFS    ", "data/pd/" + os.environ.get("BDATA", "pd_vanilla") + ".npz"),
                    ("scratch", os.path.join(stage, os.environ.get("BDATA", "pd_vanilla") + ".npz"))):
    t = time.time()
    d = np.load(path)
    _ = d["pcds"].shape, d["T_w_es"].shape
    print(f"[phase] np.load from {label}: {time.time()-t:.1f}s")
PY

echo "=== 120 steps, variant $BVARIANT, bf16, data on scratch ==="
t2=$(date +%s)
CUDA_VISIBLE_DEVICES=0 python3 -u train.py \
    --variant "$BVARIANT" --data "$STAGE/${BDATA}.npz" \
    --steps 120 --batch 4 --device cuda --amp \
    --val-every 150 --val-batches 8 --save-every 150 \
    --out "$STAGE/ck"
echo "[phase] 120 training steps: $(( $(date +%s) - t2 ))s"
echo "total: $(( $(date +%s) - t0 ))s"
