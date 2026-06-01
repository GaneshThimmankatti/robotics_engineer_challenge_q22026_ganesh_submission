#!/usr/bin/env bash
# Convenience wrapper — activates the venv and runs run_aloha.py with python3.10.
# Usage: bash run.sh [any run_aloha.py flags, e.g. --no-render --n-episodes 10]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/.venv/bin/activate"

# dm_control (used by gym_aloha) needs an explicit OpenGL backend.
# osmesa = CPU software offscreen rendering; always produces valid rgb_array frames
# that the pygame HumanRendering wrapper can display. EGL conflicts with X11/GLX on
# this machine. Override with MUJOCO_GL=egl if you have a headless EGL setup.
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"

exec python3.10 "${SCRIPT_DIR}/run_aloha.py" "$@"
