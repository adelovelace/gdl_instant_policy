#!/usr/bin/env bash
# CoppeliaSim needs an X display even in headless mode, so every command runs
# under a virtual one.
#
# Xvfb is started by hand rather than through xvfb-run. xvfb-run waits for the
# X server to raise SIGUSR1 to signal readiness ("wait || :" in the wrapper),
# and that handshake never completes under qemu emulation (linux/amd64 on Apple
# Silicon): Xvfb comes up fine but the wrapper blocks forever and never runs the
# command. Polling for the server's socket is portable and works either way.
set -e

# A free display number, so several evaluation workers can run side by side.
pick_display() {
    local n
    for n in $(seq 99 160); do
        if [ ! -e "/tmp/.X11-unix/X${n}" ] && [ ! -e "/tmp/.X${n}-lock" ]; then
            echo "$n"
            return 0
        fi
    done
    echo "entrypoint: no free X display number in 99..160" >&2
    return 1
}

DISPLAY_NUM="$(pick_display)"
XVFB_LOG="/tmp/xvfb.${DISPLAY_NUM}.log"

Xvfb ":${DISPLAY_NUM}" -screen 0 1280x1024x24 \
    +extension GLX +render -noreset -nolisten tcp >"${XVFB_LOG}" 2>&1 &
XVFB_PID=$!
trap 'kill "${XVFB_PID}" 2>/dev/null || true' EXIT

# Wait for the socket, up to 60s (emulated startup is slow).
for _ in $(seq 1 600); do
    [ -e "/tmp/.X11-unix/X${DISPLAY_NUM}" ] && break
    if ! kill -0 "${XVFB_PID}" 2>/dev/null; then
        echo "entrypoint: Xvfb exited during startup:" >&2
        cat "${XVFB_LOG}" >&2
        exit 1
    fi
    sleep 0.1
done

if [ ! -e "/tmp/.X11-unix/X${DISPLAY_NUM}" ]; then
    echo "entrypoint: Xvfb did not come up within 60s:" >&2
    cat "${XVFB_LOG}" >&2
    exit 1
fi

export DISPLAY=":${DISPLAY_NUM}"

# There is a real display now, so let Qt use it: QT_QPA_PLATFORM=offscreen
# suppresses the GL context CoppeliaSim's vision sensors render into, which
# would otherwise yield empty point clouds.
unset QT_QPA_PLATFORM

exec "$@"
