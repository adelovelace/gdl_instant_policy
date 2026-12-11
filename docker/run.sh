#!/usr/bin/env bash
# Convenience wrapper: runs a command inside the simulation image with this
# repo mounted at /workspace.
#
#   ./docker/run.sh                      -> interactive shell
#   ./docker/run.sh python3 docker/smoke_test.py
#   ./docker/run.sh python3 docker/bench_sim.py --minimal
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-instant-policy-sim:latest}"

# The authors' clone is a sibling directory, outside this repo, and is needed
# inside the container for the released weights (the reference policy) and for
# instant_policy.pyi. Mounted read-only on purpose: it is upstream code, read
# and never modified, and :ro makes that a filesystem guarantee rather than a
# convention. Override with REFERENCE_DIR=... if the clone lives elsewhere.
REFERENCE_DIR="${REFERENCE_DIR:-$(cd "${PROJECT_ROOT}/.." && pwd)/instant_policy}"

MOUNTS=(-v "${PROJECT_ROOT}:/workspace")
if [ -d "${REFERENCE_DIR}" ]; then
    MOUNTS+=(-v "${REFERENCE_DIR}:/reference:ro")
else
    echo "run.sh: note: no reference clone at ${REFERENCE_DIR};" \
         "/reference will be absent (fine unless you need the released weights)." >&2
fi

# -t only when attached to a terminal, so this works in scripts and CI too.
TTY_FLAGS=(-i)
[ -t 0 ] && TTY_FLAGS+=(-t)

exec docker run --rm "${TTY_FLAGS[@]}" \
    --platform linux/amd64 \
    "${MOUNTS[@]}" \
    -w /workspace \
    "${IMAGE}" \
    "${@:-bash}"
