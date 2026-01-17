#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${1:-.venv}"

python3 -m venv "$VENV_DIR"

if [[ -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
else
  echo "Virtual environment activation script not found at $VENV_DIR/bin/activate" >&2
  exit 1
fi

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo "Virtual environment setup complete at $VENV_DIR"
