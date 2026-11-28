#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

mkdir -p build/reports build/presentacion

echo "Generando tablas LaTeX y resumen de la Fase 5 desde los JSON..."
uv run python -m src.fase5.tablas_latex_f5

echo "Compilando informe de Fase 5..."
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/reports reports/informe_fase5.tex

echo "Compilando presentación de Fase 5..."
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/presentacion slides/presentacion_fase5.tex

echo "Informes de Fase 5 generados en build/"
