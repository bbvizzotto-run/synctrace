#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MPLCONFIGDIR="$PWD/experiments/cache/matplotlib"
mkdir -p experiments/logs "$MPLCONFIGDIR"
exec > >(tee -a experiments/logs/reference_baselines.log) 2>&1
python_bin="${SYNCTRACE_PYTHON:-python}"
"$python_bin" -c "import torch"
dataset_root="${1:?provide the authorized FakeAV dataset directory}"
original_log="${2:?provide the original SIVP campaign log to wait for}"
echo "Waiting for original campaign completion: $original_log"
while ! rg -q '^Completed frozen SIVP campaign at ' "$original_log"; do
    if rg -q '^Traceback|^.*Error:|^.*Exception:' "$original_log"; then
        echo "Original campaign failed; review its log before running comparisons" >&2
        exit 1
    fi
    sleep 30
done
echo "Starting reference baselines at $(date -Is)"
for backbone in av_cnn cnn_lstm_transformer cross_modal_transformer; do
    "$python_bin" -u scripts/run_campaign.py --config "config/baseline_${backbone}.yaml" \
        --data-root "$dataset_root" --stage all --device cuda --ablations full
    "$python_bin" scripts/summarize_campaign.py \
        "experiments/reports/synctrace_sivp_v1_${backbone}_fakeavceleb_seed42.json" \
        "experiments/reports/synctrace_sivp_v1_${backbone}_fakeavceleb_seed52.json" \
        "experiments/reports/synctrace_sivp_v1_${backbone}_fakeavceleb_seed62.json" \
        --output "experiments/reports/synctrace_sivp_v1_${backbone}_summary.json"
done
echo "Completed reference baselines at $(date -Is)"
