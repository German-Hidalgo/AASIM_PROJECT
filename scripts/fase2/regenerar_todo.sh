#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

opciones=(
  --pulsedb "${PULSEDB:-data/raw/datos_drive/PulseDB_v2_0}"
  --n-por-fuente "${N_POR_FUENTE:-40}"
  --k-ventanas "${K_VENTANAS:-60}"
  --partes "${PARTES:-2}"
  --semilla "${SEMILLA:-20260920}"
)
[[ "${FORZAR:-0}" == "1" ]] && opciones+=(--forzar)
[[ "${SALTAR_LATEX:-0}" == "1" ]] && opciones+=(--sin-latex)

exec bash scripts/ejecutar.sh --fase 2 1 "${opciones[@]}"
