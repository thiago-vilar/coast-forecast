#!/usr/bin/env bash
# Donor-day permutation of experiment 06 on all 3872 issues of 2015-2025 (one GPU, ~11 h on an RTX 3090).
# First a 3-issue test with automatic checks (condition A = stored full-grid forecast; swapping with the same day
# leaves the forecast unchanged); if it passes, the full run. Relaunching resumes where it stopped.
#   export CF_NETWORK=/path/to/coast-forecast/network CF_DATA=/path/to/data_zarr CF_FULLGRID=/path/to/full_grid
#   bash run_permutation.sh /path/to/output
set -uo pipefail
AQUI=$(cd -- "$(dirname -- "$0")" && pwd -P); BASE=${1:?usage: bash run_permutation.sh OUTPUT_DIR}
PY=${PYTHON:-python}; PARTES=${PARTES:-1}; FRAC=${FRAC:-0.95}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$BASE"; exec 9>"$BASE/permuta06.lock"; flock -n 9 || { echo "FALHA: já em execução"; exit 1; }
log() { echo "$(date '+%F %T') $*" | tee -a "$BASE/pipeline.log"; }
if [ ! -e "$BASE/teste_ok" ]; then
  log "TESTE: 3 emissões"
  "$PY" "$AQUI/permute_donor_day.py" --out "$BASE/teste" --teste 3 >>"$BASE/teste.log" 2>&1 \
    || { tail -n 15 "$BASE/teste.log"; log "FALHA no teste (ver $BASE/teste.log)"; exit 1; }
  grep -q "verificação auto-troca OK" "$BASE/teste.log" || { log "FALHA: verificação auto-troca ausente"; exit 1; }
  touch "$BASE/teste_ok"; log "TESTE OK"
fi
log "INICIO: $PARTES processos, fração de GPU $FRAC cada"
pids=()
for ((i = 0; i < PARTES; i++)); do
  "$PY" "$AQUI/permute_donor_day.py" --out "$BASE/rodada" --parte "$i" --partes "$PARTES" --fracao_gpu "$FRAC" >>"$BASE/parte$i.log" 2>&1 &
  pids+=($!); sleep 90
done
falha=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { falha=1; log "parte $i falhou"; }; done
log "emissões gravadas: $(ls "$BASE/rodada/emissoes"/*.npz 2>/dev/null | grep -vc tmp)"
(( falha )) && { log "FALHA: relance o mesmo comando para retomar"; exit 1; }
log "FIM OK"
