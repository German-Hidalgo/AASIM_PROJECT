# AASIM_PROJECT

Sistema AASIM: software como dispositivo médico (SaMD) para la estimación continua de PAS, PAD y PAM a partir de derivaciones de ECG.

Este repositorio contiene el informe y la presentación de la Fase 1 y los entregables de la **Fase 2** (preparación de datos, gobernanza y mitigación de riesgos de validez): pipeline de preprocesamiento, Data Quality Report, diccionario de datos con esquema de metadatos y matriz de riesgos de validez. Los datos de trabajo son **PulseDB v2.0** (MIMIC-III y VitalDB).

Equipo: Juan Manuel Buitrago (validación clínica), Luis Carlos Rocha (ingeniería TI) y German Alberto Hidalgo (ética, privacidad y calidad).

## 1. Requisitos

| Herramienta | Uso |
|---|---|
| Python 3.13 y [uv](https://docs.astral.sh/uv/) | entorno y dependencias (`.python-version`, `pyproject.toml`, `uv.lock`) |
| TeX Live (`latexmk`, `xelatex`, `babel-spanish`, `beamer`, `tikz`) | informe, presentaciones y PDFs de la Fase 2 |
| `pandoc` | conversión de los informes Markdown de la Fase 2 a PDF |
| `pdfunite` (poppler-utils), opcional | PDF único con los tres informes de la Fase 2 |
| PulseDB v2.0 en `data/raw/datos_drive/PulseDB_v2_0/` | datos (603 GB, no se versionan) |

## 2. Instalación y verificación del código

```bash
uv sync --locked
uv run ruff check .
uv run ruff check . --fix
# Corrección de errores seguros
uv run ruff format --check .
uv run ruff format .
# Corrección de formato
uv run pytest -q
# 62 pruebas: filtros causales, SQI, características (ECG, PPG, PAT), particiones,
# carpetas por paciente, ejecutor por fases, curvas de aprendizaje, metadatos y transformaciones
```

### Scripts de `uv add` (dependencias acumuladas)

`pyproject.toml` y `uv.lock` ya incluyen todo lo siguiente; estos comandos solo son necesarios para reconstruir el proyecto desde cero:

```bash
# Base del proyecto
uv add "matplotlib>=3.9,<4" "numpy>=2,<3" "scipy>=1.14,<2"
# Fase 2: wavelets, tablas, lectura de MATLAB v7.3 (HDF5) y validación de metadatos
uv add PyWavelets pandas h5py jsonschema
# Desarrollo
uv add --dev "pytest>=8.3,<10" "ruff>=0.12,<1"
```

## 3. Ejecutar solo las fases (o pasos) que se necesiten

```bash
bash scripts/ejecutar.sh --listar                   # fases y pasos disponibles
bash scripts/ejecutar.sh --fase 2                   # solo la Fase 2
bash scripts/ejecutar.sh --fase 3                   # solo la Fase 3
bash scripts/ejecutar.sh --fase 2 3 --sin-latex     # Fase 2 y luego Fase 3, sin PDFs
bash scripts/ejecutar.sh --fase 3 --pasos curvas    # solo las curvas de aprendizaje
bash scripts/ejecutar.sh --fase 2 --pasos particiones,muestra,carpetas --forzar
```

| Fase | Pasos (en orden) |
|---|---|
| 1 | `informe`, `presentacion` |
| 2 | `verificacion` (ruff + pytest), `catalogo`, `particiones`, `muestra` (ECG + PPG, por partición y estrato de PAS), `carpetas` (train/val/test por paciente), `dqr`, `figuras_sinteticas`, `informes`, `presentacion` |
| 3 | `verificar_carpetas`, `abt`, `modelado` (bloques 1-8), `curvas` (bloque 9), `cv` (bloque 10: CV de 10 pliegues por paciente), `secuencias`, `hibrida` (bloque 11: LSTM ‖ CNN), `informes` |

Opciones: `--pulsedb RUTA`, `--n-por-fuente 250`, `--k-ventanas 20` (ventanas **útiles** por paciente), `--partes 2`, `--semilla 20260920`, `--forzar` (rehace catálogo y muestra; la muestra previa se mueve a `pulsedb_muestra_anterior_<fecha>`, no se borra), `--sin-latex`, `--sin-pruebas`, `--continuar` (no se detiene si falla un paso). La lógica vive en `src/ejecutar_fases.py`.

> **Muestreo por partición (Paso 2).** Los pacientes se eligen dentro de cada partición del manifiesto patient-wise (70/15/15), por fuente y estrato de PAS mediana, con un 32 % de hipertensos (al menos 150 con 500 pacientes) (`src/ingestion/plan_muestreo.py`). Por eso `particiones` va antes de `muestra`. Para simular el plan sin leer las ondas: `uv run python -m src.ingestion.plan_muestreo --n-por-fuente 250`.

`bash scripts/fase2/regenerar_todo.sh` se conserva por compatibilidad: equivale a `--fase 2 1` y sigue leyendo las variables `PULSEDB`, `N_POR_FUENTE`, `K_VENTANAS`, `PARTES`, `SEMILLA`, `FORZAR=1` y `SALTAR_LATEX=1`.

> **Muestra con PPG.** La muestra anterior (sin PPG) no es compatible con el nuevo encabezado: la primera vez ejecute `bash scripts/ejecutar.sh --fase 2 3 --forzar --sin-latex` con PulseDB montado.

> **Catálogo e identificadores.** El catálogo asigna identificadores `SUBJ-xxxxx` por permutación aleatoria (privacidad, RNF1). Rehacerlo cambia los identificadores y obliga a rehacer muestra, particiones e informes; por eso el script solo lo ejecuta si no existe. Para reproducir exactamente un catálogo previo use `--semilla`.

## 4. Paso a paso

Todos los comandos se ejecutan desde la raíz del repositorio.

```bash
# 1. Catálogo: metadatos y etiquetas de los 5 361 sujetos (lee solo Info_Files; ~40 s)
uv run python -m src.ingestion.pulsedb_catalog \
    --info data/raw/datos_drive/PulseDB_v2_0/Info_Files/PulseDB_Info.mat

# 2. Muestra de formas de onda: filtrado causal a 125 Hz, compuerta SQI,
#    65 características y latencia. Reanudable; --parte/--partes paralelizan.
#    Requiere el manifiesto de particiones (paso 3): ejecute el paso 3 antes que este.
uv run python -m src.ingestion.pulsedb_sample \
    --raiz-pulsedb data/raw/datos_drive/PulseDB_v2_0 \
    --n-por-fuente 250 --k-ventanas 20 --tiempo-max 1000000000

# 3. Particiones patient-wise 70/15/15, leave-one-site-out y certificado de
#    intersección vacía
uv run python -m src.partitioning.partition_pulsedb

# 3b. Carpetas data/splits/{train,val,test}/<SUBJ>/ (un paciente en una sola carpeta)
uv run python -m src.partitioning.organizar_splits
uv run python -m src.partitioning.organizar_splits --solo-verificar

# 4. Estadísticas, tablas y figuras del DQR con datos reales (figures/pulsedb)
uv run python -m src.reports.pulsedb_dqr_analysis

# 5. Figuras de verificación funcional con datos sintéticos (figures/verificacion_sintetica)
uv run python -m src.reports.generate_visualizations --synthetic-demo
```

### Informes de la Fase 2 (Markdown a PDF)

```bash
bash scripts/fase2/construir_informes_fase2.sh
```

Lee `reports/data_quality_report.md`, `reports/data_dictionary.md` y `reports/validity_risks_assessment.md` y escribe los PDFs en `build/reports/`.

### Ejecute el reproducible con el siguiente comando:

```bash
latexmk -pdf -xelatex -interaction=nonstopmode -halt-on-error -outdir=build/reports reports/informe.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/presentacion slides/presentacion.tex
# Presentación de la Fase 2 (usa las figuras de figures/pulsedb)
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build/presentacion slides/presentacion_fase2.tex
```

## 5. Estructura

```text
config/metadata_schema.json     esquema JSON de metadatos por sesión (versión 1.1.0)
data/raw/                       datos originales (no versionados)
data/processed/                 catálogo, muestra, particiones y ABT (no versionados)
data/splits/                    train/val/test con una carpeta por paciente (no versionado)
data/metadata/                  tabla de correspondencia RESTRINGIDA (no versionada)
src/preprocessing/              filtros causales, censura de etiquetas, transformaciones, validación de metadatos
src/sqi/                        bSQI, kSQI, pSQI y compuerta de descarte (RF4)
src/features/                   morfología, HRV, wavelets, GLCM; RMS, frecuencias, picos,
                                cruces por cero y curtosis de ECG y PPG; tiempo de llegada del pulso
src/partitioning/               particiones patient-wise, site-wise, certificado y carpetas por paciente
src/modeling/                   Fase 3: ABT, baselines, avanzados, tuning, clasificación y curvas
src/ejecutar_fases.py           ejecutor por fases (scripts/ejecutar.sh)
src/ingestion/                  catálogo y muestreo de PulseDB v2.0
src/reports/                    figuras y estadísticas del DQR
tests/                          pruebas automáticas (pytest)
reports/                        informes en Markdown y LaTeX
figures/                        figuras generadas (PNG y SVG)
slides/                         presentaciones (Beamer)
scripts/                        ejecutar.sh (por fases); fase2/ y fase3/: construcción de PDFs
build/                          PDFs y auxiliares de compilación
```

## 6. Resultados de la Fase 2 (resumen)

Caracterización preliminar sobre PulseDB v2.0: catálogo completo (5 361 sujetos, 5 245 454 segmentos) y una muestra de ondas de 41 sujetos y 2 042 ventanas. Detalle en `reports/`.

- Cuota ISO 81060-2 de PAD ≥ 100 mmHg: 0.65 % (mínimo 5 %); en la partición de prueba, PAS ≥ 160 mmHg: 4.7 %.
- Desfase de alineación `ABP_Lag` mayor de 50 ms en el 99.7 % de las ventanas de la muestra.
- Compuerta de calidad: 45.7 % de rechazo (99 % por pSQI); cociente de rechazo 2.02 por edad y 1.61 por estrato de PAS.
- Latencia por ventana: media de 12.5 ms en el equipo de trabajo (límite de 5 s).
- Partición patient-wise 3 732 / 800 / 800 sujetos con intersección vacía certificada.
- Las puertas G1, G5, G6 y G8 no se cumplen: la Fase 3 no queda autorizada con los umbrales y la fuente actuales.

Las cifras de las ondas provienen de una muestra y son un diagnóstico, no desempeño clínico.

## 6b. Características de ECG y PPG, carpetas y curvas de aprendizaje

- **Características (Etapa 1).** Para el ECG y el PPG de cada ventana: voltaje RMS, frecuencia media y mediana (Welch), picos (número, frecuencia, amplitud e intervalos), cruces por cero, curtosis y asimetría; con ambas señales, el tiempo de llegada del pulso (PAT) al pico y a la máxima pendiente del PPG. La ABP nunca entra al modelo (es la fuente de la etiqueta). Detalle en `reports/data_dictionary.md`, sección 8.6.
- **Carpetas (Etapa 2).** `data/splits/{train,val,test}/<SUBJ>/ventanas.csv` y `senales.npz` (ECG y PPG crudos). La ABT de la Fase 3 se construye desde estas carpetas y antes verifica que ningún paciente esté en dos de ellas (`certificado_carpetas.json`).
- **Curvas (Etapa 4, bloque 9).** `results/modeling/fase3/figuras/curva_epocas_mlp.png` (pérdida y MAE por época), `curva_iteraciones_lightgbm.png` y `curva_tamano_muestra.png`, con el diagnóstico (subajuste, sobreajuste, varianza alta o ajuste adecuado) en `curvas_aprendizaje.json` y en consola. Entrenamiento = `train`, validación = `val`; `test` no se toca.

- **CV de 10 pliegues (bloque 10).** `src/modeling/validacion_cruzada.py`: 10 grupos de pacientes (9 entrenan, 1 evalúa), con MAE/RMSE/r y, para hipertensa (PAS ≥ 140) vs no y para 3 clases, AUC, precisión, recall, F1 y exactitud. Salidas en `results/modeling/fase3/cv10/` y figuras `cv_*.png`.
- **Diagnóstico de capas.** `src/modeling/diagnostico_capas.py`: norma de pesos y gradientes de cada capa por época, con veredicto (`memoriza`, `inactiva`, `estable`) y presupuesto de parámetros por paciente. Figura `pesos_por_capa_hibrida.png`.
- **Red híbrida LSTM ‖ CNN (bloque 11).** `src/modeling/red_hibrida.py`: rama LSTM muchos-a-muchos sobre la secuencia de latidos (RR, PAT) en paralelo con una rama convolucional sobre ECG+PPG, fusión y salida de PAS; dropout, normalización y parada temprana. Reparto 65/20/15 por paciente; curvas en `curva_epocas_hibrida.png`. Requiere `senales.npz` (muestra nueva con PPG).

## 7. Datos, privacidad y licencias

- `data/raw/`, `data/processed/` y `data/metadata/tabla_correspondencia_RESTRINGIDA.csv` no se versionan (`.gitignore`); la tabla de correspondencia guarda los nombres originales de PulseDB y debe custodiarse con acceso restringido.
- Los informes suprimen o agrupan celdas con menos de 5 sujetos.
- PulseDB conserva las licencias de sus fuentes: ODbL (MIMIC-III) y CC BY-NC-SA 4.0 (VitalDB). El uso comercial requiere revisión legal.
- Los filtros de la ruta de inferencia son causales; el modo de fase cero solo se admite para auditoría retrospectiva.

## 8. Fase 5: decisión go/no-go y sandbox (modo sombra)

- **Parte A** (`--fase 5`): evaluación estratificada, matrices de confusión, ROC/PR por estrato, lift/gain, propuesta go/no-go y plan de mitigación. La decisión la **propone** el código (`config/reglas_go_no_go.json`) y la **firman** tres personas en `config/aprobacion_fase5.json` copiando el `hash_evidencia` de `results/evaluation/fase5/decision_go_no_go.json`. Sin firma vigente el estado es `PROPUESTA`.
- **Parte B** (solo con decisión firmada `GO` o `GO_CONDICIONAL`): linaje, registro de modelos, replay en sandbox, monitoreo y mantenimiento. Sin firma, esos pasos salen OMITIDO.
- **Promoción (CD)**: manual, tras la firma: `uv run python -m src.mlops.registro_modelos --promover <versión>`. No hay despliegue automático.
- **Servidor del sandbox** (no es un paso de `ejecutar_fases`; proceso de larga duración, solo `127.0.0.1`): `uv run python -m src.serving.servidor --modelo build/modelos/aasim_pas/<versión> --puerto 8765`.
- **Códigos de salida** de las Fases 4 y 5: `0` OK; `1` error; `2` guarda de seguridad (R4, firma inválida, privacidad); `3` no aplica (OMITIDO); `4` monitoreo en alerta (OK con aviso).
- Gobernanza y auditoría: `docs/politica_mantenimiento.md`. Techo regulatorio: sandbox de investigación; nunca uso clínico.
