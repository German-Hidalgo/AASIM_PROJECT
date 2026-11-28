#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

mkdir -p build/reports build/presentacion

echo "Generando tablas LaTeX y semáforo de la Fase 4 desde los JSON..."
uv run python -m src.evaluation.tablas_latex

echo "Compilando informe de Fase 4..."
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/reports reports/informe_fase4.tex

echo "Compilando presentación de Fase 4..."
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/presentacion slides/presentacion_fase4.tex

echo "Informes de Fase 4 generados en build/"
