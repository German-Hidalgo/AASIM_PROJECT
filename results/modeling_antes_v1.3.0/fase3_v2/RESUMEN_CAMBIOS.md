# Resumen de cambios - Fase 3 v2 (PAT corregida, ABT v1.2.0, escalera v2)

Todo con datos de DESARROLLO (train + val). El test congelado no se ha tocado: se evaluará una sola vez, con el modelo ya elegido (regla R4).

## 1. Bug de la PAT

La onda de pulso del PPG llega a la pinza ~550 ms (MIMIC) y ~710 ms (VitalDB) después de la onda R por un retardo del equipo, constante dentro del paciente. La búsqueda antigua (0.10-0.60 s tras la R) lo cortaba: la mayoría de las ventanas quedaban sin PAT y las demás emparejaban latidos equivocados (ρ con la PAS = +0.14, signo al revés). Corrección: pie del PPG (máxima pendiente en los 0.4 s previos al pico), moda de los retardos R -> pie entre 0.30 y 1.20 s, emparejamiento 1 a 1 a +-60 ms de la moda y QC por ventana (>= 4 latidos y DE <= 30 ms -> `feat_pat_valida`).

| Indicador (desarrollo) | Antes (v1.1.0) | Después (v1.2.0) |
|---|---|---|
| Ventanas con PAT válida | 32.5 % | 98.9 % |

| Fuente | Pacientes | % ventanas válidas | Retardo mediano (ms) | DE intra-paciente mediana (ms) | ρ PAT-PAS mediana | % pacientes ρ < 0 |
|---|---|---|---|---|---|---|
| MIMIC | 205 | 99.9 % | 576 | 13.5 | -0.265 | 78.7 % |
| VitalDB | 212 | 97.8 % | 720 | 16.5 | -0.490 | 81.9 % |
| Total | 417 | 98.9 % | 648 | 14.8 | -0.362 | 80.3 % |

Criterios de aceptación: fraccion_valida_ge_60 = sí, mediana_pat_por_fuente_en_rango = sí, de_intra_mediana_le_30 = sí, rho_mediana_negativa = sí. Histogramas: diagnostico_pat_MIMIC.png, diagnostico_pat_VitalDB.png (en `results/modeling/fase3/`).

## 2. Variables eliminadas

ABT v1.2.0: 35 columnas `feat_*` (60 eliminadas). Mismas ventanas, pacientes y particiones que la v1.1.0 (verificado por `subject_id` + `win_index`).

| Motivo | Columnas |
|---|---|
| duplicada de feat_r_amplitude_mv | `feat_ecg_amp_picos_media` |
| duplicada de feat_ecg_cruces_cero_por_s (misma duración) | `feat_ecg_cruces_cero` |
| duplicada de feat_ecg_freq_media_hz | `feat_ecg_freq_mediana_hz` |
| duplicada de feat_hrv_mean_nn_ms | `feat_ecg_intervalo_picos_media_ms`, `feat_ppg_intervalo_picos_media_ms` |
| duplicada de feat_hrv_sdnn_ms | `feat_ecg_intervalo_picos_sd_ms`, `feat_hrv_sd2_ms` |
| duplicada de feat_hrv_mean_nn_ms (n latidos en 9 s) | `feat_ecg_n_picos` |
| duplicada de feat_hrv_mean_nn_ms (lpm x intervalo = 60 000) | `feat_ecg_picos_lpm`, `feat_ppg_picos_lpm` |
| ruido: |rho Spearman| con la PAS < 0.09 | 43 columnas (`feat_glcm_qrs_asm` ...) |
| duplicada de feat_hrv_rmssd_ms (SD1 = RMSSD / sqrt(2)) | `feat_hrv_sd1_ms` |
| constante: la banda VLF (< 0.04 Hz) no se resuelve en 10 s | `feat_hrv_vlf_ms2` |
| duplicada de feat_ecg_cruces_cero_por_s | `feat_ppg_cruces_cero`, `feat_ppg_cruces_cero_por_s` |
| duplicada de feat_hrv_mean_nn_ms (fundamental = FC) | `feat_ppg_freq_mediana_hz` |
| duplicada de feat_hrv_mean_nn_ms (n pulsos en 9 s) | `feat_ppg_n_picos` |
| duplicada de feat_qtc_fridericia_ms | `feat_qtc_bazett_ms` |

Parejas restantes con |ρ| >= 0.95: ninguna.

## 3. Escalera de modelos (sin calibración)

Escalera v2: Dummy -> Ridge núcleo -> LightGBM regularizado (sin `2_lineal_pat` ni la red híbrida, que queda como anexo). Criterio: IC 95 % bootstrap por paciente de MAE_dummy - MAE_modelo > 0, brecha <= 30 %, AUC >= 0.65 con DE <= 0.10.

| Escalón | MAE | MASE | Δ vs Dummy (IC 95 %) | Brecha (%) | AUC ± DE | Mejora sig. | Brecha OK | AUC OK | Cumple |
|---|---|---|---|---|---|---|---|---|---|
| Dummy (media) | 19.58 | 1.000 | - | 0.1 | 0.500 ± 0.000 | no | sí | no | no |
| Ridge Núcleo Fisiológico | 18.97 | 0.969 | 0.61 [0.24; 0.97] | 0.7 | 0.622 ± 0.072 | sí | sí | no | no |
| LightGBM Regularizado | 18.71 | 0.956 | 0.86 [0.41; 1.31] | 8.9 | 0.620 ± 0.055 | sí | sí | no | no |

### Antes / después

| Escalón | MAE v1.1.0 (escalera v1) | MAE v1.2.0 (escalera v2) | MASE antes | MASE después | AUC antes | AUC después | Brecha antes (%) | Brecha después (%) |
|---|---|---|---|---|---|---|---|---|
| Dummy (media) | 19.58 | 19.58 | 1.000 | 1.000 | 0.500 | 0.500 | 0.1 | 0.1 |
| Lineal solo PAT | 19.46 | - | 0.994 | - | 0.537 | - | 0.2 | - |
| Ridge Núcleo Fisiológico | 18.80 | 18.97 | 0.960 | 0.969 | 0.633 | 0.622 | 0.5 | 0.7 |
| LightGBM Regularizado | 18.54 | 18.71 | 0.947 | 0.956 | 0.634 | 0.620 | 9.5 | 8.9 |
| Red Híbrida LSTM ‖ Conv1D | 18.77 | - | 0.959 | - | 0.627 | - | 10.0 | - |

Modelo elegido antes: **ninguno** · después: **ninguno**.

## 4. Modo calibrado (línea principal)

Antes (v1.1.0, Ridge calibrado alpha = 100, todas las delta-features): MAE 12.66 mmHg, ME ± DE -1.01 ± 17.72, AUC ventana 0.858, AUC paciente 0.886.

Después (ABT vigente; `delta_feat_pat_pie_media_ms` presente: sí):

| Modelo | MAE | ME ± DE | AAMI | AUC ventana | AUC paciente | MAE v1.1.0 | AUC pac. v1.1.0 |
|---|---|---|---|---|---|---|---|
| solo_calibracion | 14.61 | -1.97 ± 21.40 | no | 0.800 | 0.825 | 14.61 | 0.825 |
| dummy_calibrado | 14.63 | -1.56 ± 21.40 | no | 0.800 | 0.825 | 14.63 | 0.825 |
| ridge_calibrado_con_pat | 13.58 | -1.27 ± 19.18 | no | 0.832 | 0.863 | 13.62 | 0.897 |
| ridge_calibrado_sin_pat | 13.51 | -1.16 ± 19.09 | no | 0.840 | 0.872 | 13.53 | 0.899 |
| lightgbm_calibrado_con_pat | 12.66 | -1.01 ± 17.72 | no | 0.858 | 0.886 | 13.60 | 0.888 |
| lightgbm_calibrado_sin_pat | 13.37 | -0.63 ± 19.09 | no | 0.848 | 0.883 | 13.62 | 0.891 |

Ablación de la PAT (aporte = MAE sin PAT - MAE con PAT):

* ridge: MAE con PAT 13.58 / sin PAT 13.51 -> aporte -0.07 mmHg; AUC paciente 0.863 / 0.872.
* lightgbm: MAE con PAT 12.66 / sin PAT 13.37 -> aporte 0.71 mmHg; AUC paciente 0.886 / 0.883.

Decaimiento del error con la distancia a la calibración (primeras 10 ventanas):

| Distancia | n | solo_calibracion | dummy_calibrado | ridge_calibrado_con_pat | ridge_calibrado_sin_pat | lightgbm_calibrado_con_pat | lightgbm_calibrado_sin_pat |
|---|---|---|---|---|---|---|---|
| 1 | 73 | 10.61 | 10.71 | 10.28 | 10.08 | 9.72 | 9.96 |
| 2 | 73 | 11.39 | 11.40 | 11.19 | 11.47 | 10.21 | 10.90 |
| 3 | 73 | 13.13 | 13.17 | 12.22 | 12.33 | 11.18 | 11.85 |
| 4 | 73 | 14.02 | 14.01 | 12.66 | 12.47 | 11.42 | 11.90 |
| 5 | 73 | 14.04 | 14.05 | 12.60 | 11.65 | 12.18 | 12.10 |
| 6 | 73 | 14.58 | 14.58 | 13.28 | 13.46 | 12.61 | 12.85 |
| 7 | 73 | 14.45 | 14.50 | 12.93 | 13.12 | 12.02 | 12.43 |
| 8 | 73 | 14.65 | 14.67 | 12.54 | 12.56 | 12.52 | 13.01 |
| 9 | 73 | 13.22 | 13.21 | 12.35 | 12.43 | 11.54 | 11.90 |
| 10 | 73 | 15.03 | 15.01 | 14.17 | 14.03 | 14.20 | 14.83 |

## 5. Frases para el informe (limitaciones)

* Estimar la presión arterial a partir del PPG (y del ECG) es un problema mal condicionado: la forma y el tiempo de la onda de pulso dependen también del tono vascular, la rigidez arterial, la frecuencia cardíaca y el equipo, de modo que una misma señal es compatible con presiones distintas en personas distintas.
* Sin calibración por paciente, el modelo apenas mejora a la predicción de la media (MASE cercano a 1), en línea con lo publicado para evaluación por paciente: la mejora esperable es del 5-15 % y el 15 % es el techo del estado del arte.
* La PAT absoluta de PulseDB incluye un retardo del equipo (~0.55 s en MIMIC, ~0.71 s en VitalDB) propio de cada paciente/monitor; solo su variación dentro del paciente tiene lectura fisiológica.
* La Sociedad Europea de Hipertensión (ESH) no recomienda los dispositivos de presión arterial sin manguito para el diagnóstico de hipertensión; su validación clínica sigue abierta.
* Por ello el uso propuesto de AASIM es de tamizaje y seguimiento CON calibración inicial con manguito, no de diagnóstico; los resultados son de prueba de concepto sobre datos de cuidados intensivos y quirófano (MIMIC, VitalDB).
