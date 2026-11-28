### Sujetos y segmentos por fuente
| fuente | sujetos | segmentos | seg_mediana | seg_max |
| --- | --- | --- | --- | --- |
| MIMIC | 2423.0 | 3791004.0 | 913.0 | 24941.0 |
| VitalDB | 2938.0 | 1454450.0 | 414.0 | 3297.0 |

### Composición de adultos (fuente / edad; F y M)
| estrato | F | M |
| --- | --- | --- |
| MIMIC / 18-39 | 78 | 112 |
| MIMIC / 40-64 | 419 | 620 |
| MIMIC / 65 o más | 520 | 672 |
| VitalDB / 18-39 | 159 | 142 |
| VitalDB / 40-64 | 720 | 763 |
| VitalDB / 65 o más | 437 | 690 |

### Cuotas ISO 81060-2 (corpus completo)
          rango       n  fraccion_observada  fraccion_minima  cumple
PAS <= 100 mmHg  871534              0.1662             0.05    True
PAS >= 160 mmHg  273041              0.0521             0.05    True
 PAD <= 60 mmHg 2519647              0.4803             0.05    True
PAD >= 100 mmHg   40841              0.0078             0.05   False

### Cuotas ISO tras la censura clínica
          rango       n  fraccion_observada  fraccion_minima  cumple
PAS <= 100 mmHg  778967              0.1532             0.05    True
PAS >= 160 mmHg  271311              0.0534             0.05    True
 PAD <= 60 mmHg 2385908              0.4694             0.05    True
PAD >= 100 mmHg   33197              0.0065             0.05   False


### Retardo ABP (ms) por fuente
| fuente | count | mean | std | min | 5% | 25% | 50% | 75% | 95% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MIMIC | 6184.0 | 154.0 | 277.0 | -896.0 | -464.0 | 248.0 | 280.0 | 304.0 | 344.0 | 464.0 |
| VitalDB | 5870.0 | 21.0 | 422.0 | -832.0 | -544.0 | -344.0 | -152.0 | 472.0 | 512.0 | 600.0 |

### Medianas de los SQI por fuente
| fuente | bsqi | ksqi | psqi | ssqi |
| --- | --- | --- | --- | --- |
| MIMIC | 1.0 | 11.59 | 0.75 | 1.84 |
| VitalDB | 1.0 | 12.33 | 0.8 | 2.31 |

### Rechazo por subgrupo
| dimensión | subgrupo | sujetos | ventanas | rechazo (%) | pSQI mediana |
| --- | --- | --- | --- | --- | --- |
| fuente | MIMIC | 250 | 6184 | 18.6 | 0.75 |
| fuente | VitalDB | 250 | 5870 | 14.7 | 0.799 |
| sexo | F | 220 | 5295 | 15.1 | 0.778 |
| sexo | M | 280 | 6759 | 18.0 | 0.78 |
| edad | 18-64 | 278 | 6333 | 10.8 | 0.779 |
| edad | 65 o más | 222 | 5721 | 23.4 | 0.778 |
| estrato PAS | <= 100 | 232 | 2118 | 21.5 | 0.773 |
| estrato PAS | 101-139 | 456 | 6610 | 14.9 | 0.785 |
| estrato PAS | 140-159 | 288 | 2402 | 16.1 | 0.772 |
| estrato PAS | >= 160 | 149 | 924 | 20.9 | 0.756 |

### Mayores correlaciones de Spearman (ventanas aceptadas)
| característica | rho_PAS | rho_PAD |
| --- | --- | --- |
| feat_pat_pendiente_media_ms | 0.181 | 0.099 |
| feat_pat_pico_media_ms | 0.18 | 0.09 |
| feat_ppg_curtosis | -0.171 | -0.034 |
| feat_qt_interval_ms | -0.092 | -0.135 |
| feat_wpd_h_01 | 0.023 | 0.125 |
| feat_s_depth_mv | -0.032 | 0.122 |
| feat_ecg_cruces_cero | 0.118 | 0.063 |
| feat_ecg_cruces_cero_por_s | 0.118 | 0.063 |
