#!/usr/bin/env bash
# Condition A (original network) on the full 41 x 25 output grid, 2015-2025, one GPU. Relaunching resumes.
#   export CF_NETWORK=/path/to/coast-forecast/network CF_DATA=/path/to/data_zarr
#   bash run_full_grid.sh /path/to/full_grid
set -euo pipefail
AQUI=$(cd -- "$(dirname -- "$0")" && pwd -P); OUT=${1:?usage: bash run_full_grid.sh OUTPUT_DIR}; PY=${PYTHON:-python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
"$PY" "$AQUI/full_grid_inference.py" --anos 2022 2025 --out "$OUT/teste"     | tee -a "$OUT.teste.log"
"$PY" "$AQUI/full_grid_inference.py" --anos 2015 2021 --out "$OUT/historico" | tee -a "$OUT.historico.log"
