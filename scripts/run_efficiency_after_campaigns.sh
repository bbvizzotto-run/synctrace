#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
python_bin="${SYNCTRACE_PYTHON:-python}"
primary_root="${1:?provide the primary project root}"
baseline_log=experiments/logs/reference_baselines.log
primary_log="$primary_root/experiments/logs/sivp_campaign.log"
mkdir -p experiments/logs
exec > >(tee -a experiments/logs/controlled_efficiency.log) 2>&1
echo "Waiting for both frozen campaigns to complete"
while ! { rg -q '^Completed frozen SIVP campaign at ' "$primary_log" &&
          rg -q '^Completed reference baselines at ' "$baseline_log"; }; do
    if rg -q '^Traceback|^.*Error:|^.*Exception:' "$primary_log" "$baseline_log"; then
        echo "A campaign failed; inspect logs before measuring efficiency" >&2
        exit 1
    fi
    sleep 30
done
"$python_bin" -u scripts/measure_efficiency.py --primary-root "$primary_root" --device cuda
echo "Completed controlled efficiency at $(date -Is)"
