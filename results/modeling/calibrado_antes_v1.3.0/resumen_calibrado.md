# Modo calibrado v2 (ABT vigente, k = 3)

Evaluación en val: 73 pacientes, 1280 ventanas. delta_feat_pat_pie_media_ms presente: True.

| Modelo | MAE | ME ± DE | AAMI | AUC ventana | AUC paciente | MAE v1.1.0 | AUC pac. v1.1.0 |
|---|---|---|---|---|---|---|---|
| solo_calibracion | 14.61 | -1.97 ± 21.40 | no | 0.800 | 0.825 | 14.61 | 0.825 |
| dummy_calibrado | 14.63 | -1.56 ± 21.40 | no | 0.800 | 0.825 | 14.63 | 0.825 |
| ridge_calibrado_con_pat | 13.58 | -1.27 ± 19.18 | no | 0.832 | 0.863 | 13.62 | 0.897 |
| ridge_calibrado_sin_pat | 13.51 | -1.16 ± 19.09 | no | 0.840 | 0.872 | 13.53 | 0.899 |
| lightgbm_calibrado_con_pat | 12.66 | -1.01 ± 17.72 | no | 0.858 | 0.886 | 13.60 | 0.888 |
| lightgbm_calibrado_sin_pat | 13.37 | -0.63 ± 19.09 | no | 0.848 | 0.883 | 13.62 | 0.891 |

Referencia v1.1.0 (Ridge calibrado, alpha = 100): MAE 13.52 mmHg, AUC ventana 0.848, AUC paciente 0.886.
