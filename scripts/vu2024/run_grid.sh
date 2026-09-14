#!/usr/bin/env bash
# Runs every slice of the Vu et al. (2024) Table 2 sweep back to back. Each line is
# independently runnable; the sweep itself is defined in configs/hparams_search/vu2024_grid.yaml
# and the training-data conditions in configs/experiment/vu2024_*.yaml.
#
#   bash scripts/vu2024/run_grid.sh          # all four conditions, 144 runs, ~1.5 h on one GPU
#   GPU=1 bash scripts/vu2024/run_grid.sh
#
# Afterwards:
#   python scripts/vu2024/aggregate_results.py && python scripts/vu2024/compare_to_paper.py
set -u
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="${GPU:-0}" HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1

for experiment in vu2024_repro vu2024_balanced vu2024_vietbelize vu2024_generalize; do
  echo "[$(date +%H:%M:%S)] sweep: experiment=$experiment"
  python src/train.py experiment="$experiment" hparams_search=vu2024_grid trainer=gpu logger=csv
done
echo "[$(date +%H:%M:%S)] GRID COMPLETE"
