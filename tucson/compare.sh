#!/usr/bin/env bash
# Compare both trees with the same runner and isolated parameter stores.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
python tucson/check.py
base=$(PYTHONPATH="$root/tucson" python -B -c 'from check import BASE; print(BASE)')
scratch=$(mktemp -d "${TMPDIR:-/tmp}/tucson-control.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
out=${1:-"$scratch/results"}
mkdir "$out"
out=$(cd "$out" && pwd)
echo "Comparing $base with $(git rev-parse HEAD)"
mkdir "$scratch/base"
for subtree in iqpilot artifacts/package_sources/iqdbc; do
  git archive --format=tar --prefix="$subtree/" "$base:$subtree" | tar -xf - -C "$scratch/base"
done
git show "$base:pyproject.toml" > "$scratch/base/pyproject.toml"

run_controls() (
  local tree=$1 label=$2 code=0
  local controls="$tree/iqpilot/selfdrive/controls"
  cd "$tree/artifacts/package_sources/iqdbc"
  export PYTHONPATH="$tree:$PWD" PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS=""
  export HYPOTHESIS_STORAGE_DIRECTORY="$scratch/hypothesis-$label"
  python iqdbc/dbc/generator/generator.py
  python -m SCons -j4 iqdbc/safety/tests/libsafety/libsafety.so
  python "$root/tucson/offline/run_tests.py" -rA --continue-on-collection-errors --color=no \
    "$controls/lib/tests" "$controls/tests" > "$out/$label.log" 2>&1 || code=$?
  tail -1 "$out/$label.log"
  if (( code > 1 )); then
    tail -20 "$out/$label.log" >&2
    exit "$code"
  fi
)

run_controls "$scratch/base" baseline
run_controls "$root" candidate
python tucson/compare_controls.py "$out/baseline.log" "$out/candidate.log"
