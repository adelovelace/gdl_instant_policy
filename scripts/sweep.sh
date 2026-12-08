#!/usr/bin/env bash
# Evaluation sweep: every trained variant over the task suite, paired by seed.
#
# One container invocation per variant, with all tasks inside it: CoppeliaSim
# takes ~40 s to launch, so launching once per variant rather than once per
# task saves most of that overhead.
#
# WHAT MAKES THIS A PAIRED COMPARISON. Three things have to be identical
# across variants, and each is pinned deliberately:
#
#   scenes  --seed is the same for every variant, and run_eval reseeds numpy
#           immediately before task.reset(), so rollout i of `baseline` faces
#           exactly the scene rollout i of `history` faces.
#   demos   collected once into runs/demos and reused. RLBench's demo planner
#           samples and does not reproduce from a fixed seed (measured: the
#           same seed gave one demo of 103 frames and then 64, final pose 1.2 m
#           apart), so re-collecting per variant would hand each variant a
#           different context and a variant could win by drawing easier demos.
#           The first variant populates the cache; the rest read it.
#   tasks   the same list in the same order, since each variant must face the
#           same work in the same sequence.
#
# What is NOT identical: EndEffectorPoseViaPlanning runs a sampling planner at
# every step, so execution jitter remains. That is why NOISE_VARIANT below
# re-runs one variant unchanged - the spread between a variant and its own
# repeat is the floor below which a difference between variants means nothing.
#
# Restartable. run_eval writes summary.json after every task and --resume is
# always passed, so an interruption costs at most the task in flight. Re-run
# this script and it continues. Note: SIGINT does not reach into the container;
# use `docker stop` to halt a run.
set -u
cd "$(dirname "$0")/.."

# Four tasks, not the harness's default six. At 2% of the paper's training
# budget success is ~0 everywhere, so the metrics that discriminate are graded
# (closest approach, blocked rate, collisions) and those are stable at 25
# rollouts. Spending the budget on task diversity instead buys more: two
# Markovian tasks, directly comparable to the paper's Table 1, and two
# multi-stage ones. The history tasks have to stay - Extension A can only help
# where a single frame is ambiguous, so a Markovian-only sweep would
# understate it rather than test it.
TASKS=${TASKS:-"lamp_on open_microwave put_rubbish_in_bin phone_on_base"}
# `-` not `:-` on these two: an explicitly empty value has to mean "none",
# and `:-` would substitute the default for it.
VARIANTS=${VARIANTS-"baseline history collision full"}
ROLLOUTS=${ROLLOUTS:-25}
EPLEN=${EPLEN:-100}
SEED=${SEED:-0}
# Which variant to re-run unchanged, to measure the noise floor. Empty to skip.
NOISE_VARIANT=${NOISE_VARIANT-baseline}
# Output root. Overridable so a plumbing check can be pointed somewhere
# harmless instead of writing into the real results.
OUT=${OUT:-runs/eval}
# Where the trained checkpoints live. The study's weights were collected under
# checkpoints/trained/, but train.py --out defaults to plain `checkpoints`, so
# a straight `python3 train.py --variant baseline ...` writes
# checkpoints/baseline/model.pt and this script used to look only in
# checkpoints/trained/ - which means it printed NO CHECKPOINT and swept
# nothing. Both locations are accepted now, CKPT_ROOT first.
CKPT_ROOT=${CKPT_ROOT:-checkpoints/trained}

# Echoes the checkpoint path for a variant, or fails if neither location has
# one. Deliberately ordered rather than globbed: if a variant has been trained
# twice, into both locations, the sweep must make the same choice every time or
# the comparison is between whichever files happened to be found.
resolve_ckpt () {          # $1 = variant
    local v="$1" p
    for p in "$CKPT_ROOT/$v/model.pt" "checkpoints/$v/model.pt"; do
        if [ -f "$p" ]; then echo "$p"; return 0; fi
    done
    return 1
}

run_variant () {           # $1 = checkpoint variant, $2 = output tag
    local v="$1" tag="$2" ck
    if ! ck="$(resolve_ckpt "$v")"; then
        echo "[$(date +%T)] $tag: NO CHECKPOINT at $CKPT_ROOT/$v/model.pt" \
             "or checkpoints/$v/model.pt, skipped"
        return
    fi
    # The resolved path, not just the variant name: which file produced a
    # result is the one thing a reader cannot recover from the console later.
    echo "[$(date +%T)] === $tag (checkpoint: $ck) ==="
    mkdir -p "$OUT/$tag"
    # tee per variant: the console carries the per-rollout detail that
    # summary.json aggregates away, and it is what saved two tasks the last
    # time a run was cut short.
    ./docker/run.sh python3 -m eval.run_eval \
        --policy "$ck" --tasks $TASKS \
        --rollouts "$ROLLOUTS" --episode-length "$EPLEN" \
        --seed "$SEED" --out "$OUT" --tag "$tag" --resume 2>&1 \
      | grep -vE "UserWarning|warnings\.warn|QStandardPaths|loadinfo" \
      | tee -a "$OUT/$tag/console.log"
    echo "[$(date +%T)] $tag done"
}

echo "[$(date +%T)] SWEEP START  tasks=[$TASKS] variants=[$VARIANTS]"
echo "              rollouts=$ROLLOUTS eplen=$EPLEN seed=$SEED out=$OUT"
echo "              checkpoints=$CKPT_ROOT"
for v in $VARIANTS; do
    run_variant "$v" "$v"
done

# Same checkpoint, same seed, same demos, different tag: everything that
# differs between this and its original run is execution jitter.
if [ -n "$NOISE_VARIANT" ]; then
    echo "[$(date +%T)] --- noise floor: re-running $NOISE_VARIANT unchanged ---"
    run_variant "$NOISE_VARIANT" "${NOISE_VARIANT}_repeat"
fi
echo "[$(date +%T)] SWEEP DONE"
