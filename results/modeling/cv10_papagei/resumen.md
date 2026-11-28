# CV10 de clasificación con y sin PaPaGei-S

417 pacientes · 8549 ventanas de desarrollo · 10 pliegues por paciente (los de ejecutar_cv) · columnas sin / con PaPaGei: 35 / 67.

## Media ± DE entre pliegues

| Tarea | Modelo | Variante | AUC | AUC paciente | Precisión | Sensibilidad | F1 | Exact. bal. |
|---|---|---|---|---|---|---|---|---|
| binaria | Dummy-mayoritaria | con_papagei | 0.500 ± 0.000 | 0.498 ± 0.005 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| binaria | Dummy-mayoritaria | sin_papagei | 0.500 ± 0.000 | 0.498 ± 0.005 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| binaria | LightGBM-clf | con_papagei | 0.671 ± 0.071 | 0.637 ± 0.110 | 0.382 ± 0.070 | 0.590 ± 0.113 | 0.461 ± 0.078 | 0.616 ± 0.059 |
| binaria | LightGBM-clf | sin_papagei | 0.651 ± 0.067 | 0.617 ± 0.098 | 0.375 ± 0.067 | 0.559 ± 0.133 | 0.445 ± 0.081 | 0.607 ± 0.062 |
| binaria | RegresionLogistica | con_papagei | 0.650 ± 0.060 | 0.617 ± 0.108 | 0.364 ± 0.061 | 0.633 ± 0.079 | 0.460 ± 0.062 | 0.609 ± 0.050 |
| binaria | RegresionLogistica | sin_papagei | 0.633 ± 0.069 | 0.593 ± 0.108 | 0.353 ± 0.056 | 0.591 ± 0.083 | 0.440 ± 0.058 | 0.592 ± 0.048 |
| binaria_130 | Dummy-mayoritaria | con_papagei | 0.500 ± 0.000 | 0.524 ± 0.043 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| binaria_130 | Dummy-mayoritaria | sin_papagei | 0.500 ± 0.000 | 0.524 ± 0.043 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| binaria_130 | LightGBM-clf | con_papagei | 0.651 ± 0.058 | 0.643 ± 0.075 | 0.514 ± 0.078 | 0.632 ± 0.083 | 0.565 ± 0.072 | 0.608 ± 0.054 |
| binaria_130 | LightGBM-clf | sin_papagei | 0.636 ± 0.056 | 0.629 ± 0.075 | 0.507 ± 0.066 | 0.607 ± 0.091 | 0.550 ± 0.064 | 0.598 ± 0.041 |
| binaria_130 | RegresionLogistica | con_papagei | 0.650 ± 0.050 | 0.641 ± 0.073 | 0.511 ± 0.063 | 0.645 ± 0.069 | 0.569 ± 0.057 | 0.609 ± 0.041 |
| binaria_130 | RegresionLogistica | sin_papagei | 0.633 ± 0.060 | 0.623 ± 0.090 | 0.507 ± 0.059 | 0.604 ± 0.075 | 0.549 ± 0.058 | 0.598 ± 0.044 |

## Diferencias pareadas por pliegue (con − sin PaPaGei): media [IC 95 % t] (pliegues > 0)

| Tarea | Modelo | auc | auc_paciente | precision | recall | f1 | exactitud_balanceada |
|---|---|---|---|---|---|---|---|
| binaria | Dummy-mayoritaria | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) |
| binaria | LightGBM-clf | 0.020 [0.007; 0.032] (9/10) | 0.020 [0.001; 0.039] (7/10) | 0.007 [-0.011; 0.025] (6/10) | 0.030 [-0.011; 0.072] (6/10) | 0.016 [-0.010; 0.042] (6/10) | 0.009 [-0.011; 0.030] (6/10) |
| binaria | RegresionLogistica | 0.017 [-0.002; 0.036] (7/10) | 0.025 [-0.005; 0.055] (8/10) | 0.011 [-0.001; 0.024] (6/10) | 0.042 [0.006; 0.078] (8/10) | 0.021 [0.004; 0.037] (9/10) | 0.017 [0.003; 0.031] (8/10) |
| binaria_130 | Dummy-mayoritaria | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) | 0.000 [0.000; 0.000] (0/10) |
| binaria_130 | LightGBM-clf | 0.015 [0.004; 0.027] (9/10) | 0.014 [-0.006; 0.034] (7/10) | 0.006 [-0.011; 0.023] (6/10) | 0.026 [0.004; 0.047] (9/10) | 0.015 [-0.002; 0.032] (7/10) | 0.010 [-0.007; 0.026] (7/10) |
| binaria_130 | RegresionLogistica | 0.017 [-0.002; 0.036] (8/10) | 0.018 [-0.021; 0.057] (6/10) | 0.004 [-0.012; 0.020] (4/10) | 0.041 [0.012; 0.071] (8/10) | 0.019 [0.002; 0.037] (8/10) | 0.011 [-0.005; 0.027] (7/10) |

## ΔAUC paciente (binaria, OOF agrupadas, bootstrap por paciente)

* LightGBM-clf: 0.020 [0.002; 0.040]
* RegresionLogistica: 0.033 [0.002; 0.064]

**papagei_mejora_clasificacion = True** (ic_inf ΔAUC paciente LightGBM-clf binaria > 0 y media de ΔAUC ventana por pliegue > 0).

**alcanza_auc_0_70 = False** (AUC ventana medio de LightGBM-clf binaria con_papagei >= 0.70).

Limitación: PaPaGei se preentrenó sin etiquetas con VitalDB, MIMIC-III y MESA; pudo ver señales de estos pacientes, pero nunca su presión.
