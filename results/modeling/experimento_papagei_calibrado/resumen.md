# Experimento PaPaGei-S en el modo calibrado (val)

k = 3 · 73 pacientes y 1280 ventanas de val · columnas delta sin / con PaPaGei: 35 / 67.

| Modelo | MAE | ME ± DE | AAMI | AUC ventana | AUC paciente |
|---|---|---|---|---|---|
| solo_calibracion | 14.61 | -1.97 ± 21.40 | no | 0.800 | 0.825 |
| ridge_con_pat | 13.58 | -1.27 ± 19.18 | no | 0.832 | 0.863 |
| ridge_con_pat_mas_fm | 13.59 | -1.06 ± 18.93 | no | 0.841 | 0.867 |
| lightgbm_con_pat | 12.66 | -1.01 ± 17.72 | no | 0.858 | 0.886 |
| lightgbm_con_pat_mas_fm | 12.61 | -0.91 ± 17.54 | no | 0.863 | 0.897 |

## IC 95 % bootstrap por paciente

* ridge: ΔMAE paciente (sin − con) 0.01 [-0.32; 0.37] mmHg · ΔAUC paciente (con − sin) 0.004 [-0.009; 0.021]
* lightgbm: ΔMAE paciente (sin − con) 0.05 [-0.17; 0.30] mmHg · ΔAUC paciente (con − sin) 0.011 [-0.002; 0.030]

Verificación: lightgbm_con_pat 12.6582 vs oficial 12.6582 mmHg (diferencia 0.0000).

**papagei_mejora_calibrado = False** (ic_inf de ΔMAE paciente (sin − con PaPaGei) > 0 en LightGBM o en Ridge).

Limitación: PaPaGei se preentrenó sin etiquetas con VitalDB, MIMIC-III y MESA; pudo ver señales de estos pacientes, pero nunca su presión.
