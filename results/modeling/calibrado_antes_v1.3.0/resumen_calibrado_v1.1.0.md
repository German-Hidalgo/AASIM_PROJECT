# Modo calibrado v2 (ABT 1.1.0, k = 3)

Evaluación en val: 73 pacientes, 1280 ventanas. delta_feat_pat_pie_media_ms presente: False.

| Modelo | MAE | ME ± DE | AAMI | AUC ventana | AUC paciente |
|---|---|---|---|---|---|
| solo_calibracion | 14.61 | -1.97 ± 21.40 | no | 0.800 | 0.825 |
| dummy_calibrado | 14.63 | -1.56 ± 21.40 | no | 0.800 | 0.825 |
| ridge_calibrado_con_pat | 13.62 | -0.87 ± 18.83 | no | 0.857 | 0.897 |
| ridge_calibrado_sin_pat | 13.53 | -0.97 ± 18.71 | no | 0.859 | 0.899 |
| lightgbm_calibrado_con_pat | 13.60 | -0.57 ± 19.39 | no | 0.842 | 0.888 |
| lightgbm_calibrado_sin_pat | 13.62 | -0.67 ± 19.42 | no | 0.842 | 0.891 |

Referencia v1.1.0 (Ridge calibrado, alpha = 100): MAE 13.52 mmHg, AUC ventana 0.848, AUC paciente 0.886.
