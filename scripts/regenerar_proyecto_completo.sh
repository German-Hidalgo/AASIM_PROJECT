#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."

extra=(--continuar)
[[ "${FORZAR:-0}" == "1" ]] && extra+=(--forzar)
[[ "${SIN_LATEX:-0}" == "1" ]] && extra+=(--sin-latex)

run() { uv run python -m src.ejecutar_fases "$@"; }

declare -a fallos=()
etapa() {
  local nombre="$1"; shift
  echo
  echo "##################################################################"
  echo "### $nombre"
  echo "##################################################################"
  if ! run "$@"; then
    fallos+=("$nombre")
  fi
}

inicio=$(date +%s)

etapa "Fases 1, 2 y 3"                --fase 1 2 3 "${extra[@]}"
etapa "Cierre del test congelado (R4)" --fase 3 --pasos cierre "${extra[@]}"
etapa "Fases 4 y 5"                   --fase 4 5 "${extra[@]}"
etapa "PDFs de la Fase 3 (con cierre)" --fase 3 --pasos informes "${extra[@]}"

echo
echo "##################################################################"
echo "### Imágenes globales"
echo "##################################################################"
uv run python -m src.reports.imagenes_globales --desde "$inicio" || fallos+=("Imágenes globales")

echo
echo "=================================================================="
if (( ${#fallos[@]} )); then
  echo "TERMINÓ CON FALLOS en: ${fallos[*]}"
  echo "Revise arriba los pasos marcados «falló» en cada resumen."
  echo "Imágenes reunidas en results/imagenes_globales/ (ver INDICE.md)."
  exit 1
fi
echo "TODO OK. Imágenes y tablas en results/imagenes_globales/ (ver INDICE.md)."
