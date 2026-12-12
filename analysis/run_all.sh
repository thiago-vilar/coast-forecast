#!/usr/bin/env bash
# Recompute every table of the paper from the published inputs (CPU only; about 1-2 h on a laptop).
#   bash run_all.sh /path/to/data [/path/to/output]
# The data folder holds the files listed in docs/data.md (Zenodo data record).
set -euo pipefail
DATA=${1:?usage: bash run_all.sh DATA_DIR [OUT_DIR]}; OUT=${2:-$(cd "$(dirname "$0")/.." && pwd)/results}
cd "$(dirname "$0")"
for s in a08_blind_test_tables a01_skill_by_band a02_ocean_share a03_four_versions a04_medium_range a05_heavy_cases \
         a06_permanova_composites a07_gam; do
  echo "== $s"; python "$s.py" --data "$DATA" --out "$OUT"
done
python check_paper_numbers.py --results "$OUT" --docs ../docs/traceability.md
