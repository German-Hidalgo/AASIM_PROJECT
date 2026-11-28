# Experimento PaPaGei-S (sin calibración, solo desarrollo)

417 pacientes · 8549 ventanas · 5 pliegues por paciente (los de la escalera) · PCA de 32 componentes ajustada por pliegue.

| Modelo | n col. | MAE pac. | Δ vs Dummy [IC 95 %] | AUC ventana | AUC paciente | Sens.* | Espec.* | Prec.* | F1* |
|---|---|---|---|---|---|---|---|---|---|
| Dummy (media) | 35 | 19.58 | - | 0.494 | 0.498 | 0.204 | 0.812 | 0.287 | 0.238 |
| Ridge Núcleo Fisiológico | 7 | 18.99 | 0.59 [0.22; 0.97] | 0.611 | 0.572 | 0.761 | 0.372 | 0.310 | 0.441 |
| LightGBM Regularizado | 35 | 18.64 | 0.94 [0.47; 1.44] | 0.625 | 0.568 | 0.301 | 0.822 | 0.386 | 0.338 |
| Ridge núcleo + PaPaGei (32 PCs) | 39 | 18.48 | 1.10 [0.65; 1.56] | 0.645 | 0.617 | 0.637 | 0.559 | 0.350 | 0.451 |
| LightGBM regularizado + PaPaGei (32 PCs) | 67 | 18.23 | 1.35 [0.84; 1.88] | 0.648 | 0.605 | 0.301 | 0.872 | 0.466 | 0.366 |

\* Optimistas: umbral de Youden elegido en OOF, solo para comparar.

## Aporte de PaPaGei

* 6a vs 3 (MAE_3 − MAE_6a, mmHg): 0.51 [0.20; 0.81]
* 6b vs 4 (MAE_4 − MAE_6b, mmHg): 0.40 [0.23; 0.58]
* ΔAUC paciente 6b − 4: 0.037 [0.017; 0.058]

**Decisión: papagei_aporta = True** (algún límite inferior > 0).

Limitación: PaPaGei se preentrenó sin etiquetas con VitalDB, MIMIC-III y MESA; pudo ver señales de estos pacientes, pero nunca su presión.
