#!/usr/bin/env bash
# Run from the repository root inside tmux. Existing outputs are never replaced.
set -euo pipefail
export PYTHONPATH=.
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MPLCONFIGDIR="$PWD/experiments/cache/matplotlib"
mkdir -p experiments/logs "$MPLCONFIGDIR"
exec > >(tee -a experiments/logs/sivp_campaign.log) 2>&1
echo "Starting frozen SIVP campaign at $(date -Is)"
venv/bin/python -u scripts/run_campaign.py --data-root ./FakeAV --stage all --device cuda
for variant in full fixed_severity no_mamba dense_attention no_sae; do
    campaign=synctrace_sivp_v1
    if [ "$variant" != full ]; then
        campaign="${campaign}_${variant}"
    fi
    venv/bin/python scripts/summarize_campaign.py \
        "experiments/reports/${campaign}_fakeavceleb_seed42.json" \
        "experiments/reports/${campaign}_fakeavceleb_seed52.json" \
        "experiments/reports/${campaign}_fakeavceleb_seed62.json" \
        --output "experiments/reports/${campaign}_summary.json"
done
echo "Completed frozen SIVP campaign at $(date -Is)"
