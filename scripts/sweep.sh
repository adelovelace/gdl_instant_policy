#!/usr/bin/env bash
# Evaluation sweep: every trained variant over the task suite, paired by seed.
#
# One container invocation per variant, with all tasks inside it: CoppeliaSim
# takes ~40 s to launch, so launching once per variant rather than once per
# task saves most of that overhead.
#
# --seed is identical for every variant, which is what makes the comparison
# paired: rollout i of `baseline` faces exactly the scene rollout i of
# `history` faces (run_eval seeds numpy, and RLBench draws its object
# placements from the global RNG).
set -u
cd "$(dirname "$0")/.."
ROLLOUTS=${ROLLOUTS:-50}
EPLEN=${EPLEN:-100}
SEED=${SEED:-0}
for v in baseline history collision full; do
  ck="checkpoints/trained/$v/model.pt"
  if [ ! -f "$ck" ]; then echo "[$(date +%T)] $v: NO CHECKPOINT, skipped"; continue; fi
  echo "[$(date +%T)] === $v ==="
  ./docker/run.sh python3 -m eval.run_eval \
      --policy "$ck" --rollouts "$ROLLOUTS" --episode-length "$EPLEN" \
      --seed "$SEED" --out runs/eval --tag "$v" 2>&1 \
    | grep -vE "UserWarning|warnings\.warn|QStandardPaths|loadinfo"
  echo "[$(date +%T)] $v exit=$?"
done
echo "[$(date +%T)] SWEEP DONE"
