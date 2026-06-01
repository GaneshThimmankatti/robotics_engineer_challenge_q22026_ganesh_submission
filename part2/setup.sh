#!/usr/bin/env bash
# Creates an isolated Python venv for Part II and installs all dependencies.
# Run once from the part2/ directory:
#   cd part2 && bash setup.sh

set -euo pipefail

VENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.venv"

echo "==> Creating virtual environment at ${VENV_DIR}"
# python3.10 is used explicitly: python3.12 (system default on this machine)
# is missing ensurepip; python3.10 ships with a working venv module.
python3.10 -m venv "${VENV_DIR}"

echo "==> Activating venv"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "==> Upgrading pip"
pip install --upgrade pip

echo "==> Installing dependencies"
pip install -r "$(dirname "${BASH_SOURCE[0]}")/requirements.txt"

echo ""
echo "Done. To activate in future sessions:"
echo "  source part2/.venv/bin/activate"
echo ""
echo "To run the policy:"
echo "  python part2/run_aloha.py"
