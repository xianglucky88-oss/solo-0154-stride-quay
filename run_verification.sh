#!/usr/bin/env bash
# Reproduce the Stride Quay coherence delivery evidence.
# Usage: ./run_verification.sh [--fast] [--skip-unittest]
set -euo pipefail
cd "$(dirname "$0")"

PROFILE_ARGS=()
RUN_UNITTEST=1
for arg in "$@"; do
  case "$arg" in
    --fast) PROFILE_ARGS+=("--fast") ;;
    --skip-unittest) RUN_UNITTEST=0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

echo "== compile =="
python3 -m compileall -q stridequay example.py verify_coherence.py coherence_demo.py tests

echo "== baseline ten workflows =="
python3 -B example.py >/dev/null
echo "baseline workflows OK"

if [[ "$RUN_UNITTEST" == "1" ]]; then
  echo "== unittest suite =="
  python3 -B -m unittest discover -s tests -v
fi

echo "== coherence acceptance verification =="
python3 -B verify_coherence.py "${PROFILE_ARGS[@]}"

echo "== demo =="
python3 -B coherence_demo.py >/tmp/coherence_demo.json
echo "demo JSON written to /tmp/coherence_demo.json"
