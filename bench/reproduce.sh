#!/usr/bin/env bash
# Reproduce Sculta's size, token and speed claims. See docs/benchmarks.md.
#
#   bench/reproduce.sh                 # build from source, download sculta-3d@0.4.6, measure, write JSON
#   bench/reproduce.sh -n 10           # any argument is passed to bench/reproduce.py (--help lists them)
#
# Needs: cargo (rustup), Python 3.9+, and node + npm for the WASM / published-package rows.
# Python dependencies are pinned in bench/reproduce/requirements.txt and installed into
# target/bench-venv, so nothing is installed globally.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
venv="$root/target/bench-venv"
py="${PYTHON:-python3}"
if [ ! -x "$venv/bin/python" ] && [ ! -x "$venv/Scripts/python.exe" ]; then
  "$py" -m venv "$venv"
fi
vpy="$venv/bin/python"
[ -x "$vpy" ] || vpy="$venv/Scripts/python.exe"
"$vpy" -m pip install --quiet --disable-pip-version-check -r bench/reproduce/requirements.txt
exec "$vpy" bench/reproduce.py "$@"
