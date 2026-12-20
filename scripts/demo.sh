#!/usr/bin/env bash
# Three dated sessions on a fresh database, then the trace of the last one.
set -euo pipefail
cd "$(dirname "$0")/.."

python=python
for candidate in .venv/bin/python .venv/Scripts/python.exe; do
  if [ -x "$candidate" ]; then python=$candidate; fi
done

output=$(mktemp)
trap 'rm -f "$output"' EXIT
"$python" scripts/scenario_moved.py | tee "$output"
session=$(sed -n 's/.*obs\.view \([A-Za-z0-9-]*\).*/\1/p' "$output")
echo
"$python" -m obs.view "$session"
