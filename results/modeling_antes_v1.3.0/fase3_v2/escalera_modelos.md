# Escalera de modelos v2 (sin calibración)

ABT: vigente · 417 pacientes · 8549 ventanas de desarrollo · 35 feat_*.

## Decisión

| Escalón | MAE | MASE | Δ vs Dummy (IC 95 %) | Brecha (%) | AUC ± DE | Mejora sig. | Brecha OK | AUC OK | Cumple |
|---|---|---|---|---|---|---|---|---|---|
| Dummy (media) | 19.58 | 1.000 | - | 0.1 | 0.500 ± 0.000 | no | sí | no | no |
| Ridge Núcleo Fisiológico | 18.97 | 0.969 | 0.61 [0.24; 0.97] | 0.7 | 0.622 ± 0.072 | sí | sí | no | no |
| LightGBM Regularizado | 18.71 | 0.956 | 0.86 [0.41; 1.31] | 8.9 | 0.620 ± 0.055 | sí | sí | no | no |

Modelo seleccionado: **ninguno**.

## Comparación con la literatura (MASE = MAE_modelo / MAE_dummy)

| Fuente | MASE | Nota |
|---|---|---|
| AASIM - Ridge Núcleo Fisiológico | 0.969 | MAE 18.97 mmHg, CV por paciente, sin calibración |
| AASIM - LightGBM Regularizado | 0.956 | MAE 18.71 mmHg, CV por paciente, sin calibración |
| González et al. 2023 | 0.80-0.95 | sin calibración, partición por paciente: 5-20 % de mejora sobre la media |
| Moulaeifard et al. 2025 (PulseDB, CalibFree) | ~0.85 | frente a predecir la mediana |

## Antes / después

| Escalón | MAE v1.1.0 (escalera v1) | MAE v1.2.0 (escalera v2) | MASE antes | MASE después | AUC antes | AUC después | Brecha antes (%) | Brecha después (%) |
|---|---|---|---|---|---|---|---|---|
| Dummy (media) | 19.58 | 19.58 | 1.000 | 1.000 | 0.500 | 0.500 | 0.1 | 0.1 |
| Lineal solo PAT | 19.46 | - | 0.994 | - | 0.537 | - | 0.2 | - |
| Ridge Núcleo Fisiológico | 18.80 | 18.97 | 0.960 | 0.969 | 0.633 | 0.622 | 0.5 | 0.7 |
| LightGBM Regularizado | 18.54 | 18.71 | 0.947 | 0.956 | 0.634 | 0.620 | 9.5 | 8.9 |
| Red Híbrida LSTM ‖ Conv1D | 18.77 | - | 0.959 | - | 0.627 | - | 10.0 | - |

Modelo elegido antes: **ninguno** · después: **ninguno**.
