# Plan de mitigación — Fase 5 AASIM

> Prueba de concepto académica. No apto para diagnóstico clínico.

## Antes del sandbox

| Id | Riesgo | Tipo | Acción | Responsable | Verificación | Estado |
|---|---|---|---|---|---|---|
| MIT-01 | Uso diagnóstico fuera de alcance | documental | Declaración regulatoria en todas las salidas; model card con usos no previstos | Hidalgo | fracción de salidas con la declaración regulatoria = 1 1.0 | abierta |
| MIT-02 | Subestimación de la HTA severa | tecnica | Corte de tamizaje con sensibilidad >= 0.90; confirmación con manguito | Buitrago | sensibilidad HTA >= 140 por paciente en sandbox >= 0.8 | abierta |
| MIT-05 | Reidentificación | documental | Solo SUBJ-xxxxx; supresión de celdas < 5; tabla de correspondencia fuera de git | Hidalgo | IDs originales encontrados por escanear_ids = 0.0 | abierta |
| MIT-06 | Artefacto alterado | tecnica | sha256 por archivo verificado antes de cargar; joblib solo desde rutas propias | Rocha | cargas con IntegridadError del artefacto en sandbox = 0.0 | abierta |
| MIT-07 | Desviación entre entrenamiento e inferencia | tecnica | Mismas funciones de features; esquema de entrada con rangos de train | Rocha | diferencia de predicción extremo a extremo vs features <= 1e-06 | abierta |
| MIT-09 | Desempeño por subgrupo: estrato_pas = >=140 (dev) | restriccion_uso | Advertir las predicciones de estrato_pas = >=140 y vigilar su MAE (peor que el resto en 9.4 mmHg, p Holm 0.000). No es aplicable automáticamente en inferencia (depende de la PAS real): se vigila en monitoreo. | Buitrago | MAE por paciente del estrato en sandbox <= 1.25 x MAE global (hoy 25.8 mmHg) | abierta |
| MIT-10 | Desempeño por subgrupo: estado_hta = HTA (dev) | restriccion_uso | Advertir las predicciones de estado_hta = HTA y vigilar su MAE (peor que el resto en 9.4 mmHg, p Holm 0.000). No es aplicable automáticamente en inferencia (depende de la PAS real): se vigila en monitoreo. | Buitrago | MAE por paciente del estrato en sandbox <= 1.25 x MAE global (hoy 25.8 mmHg) | abierta |
| MIT-11 | Error crítico de categoría (cruce grave en 4.1% de los pacientes) | tecnica | Toda predicción 'normotenso' o 'hipertensa' se confirma con manguito; revisar casos en la galería | Buitrago | tasa de cruce grave por paciente <= 0.02 | abierta |
| MIT-12 | Criterio escalera_aprobo_modelo en rojo | tecnica | Llevar escalera_aprobo_modelo a verde (valor actual: None) | Rocha | criterio escalera_aprobo_modelo en verde en la próxima evaluación | abierta |
| MIT-13 | Criterio mae_paciente_vs_dummy en amarillo | tecnica | Llevar mae_paciente_vs_dummy a verde (valor actual: 0.9468141800608081) | Rocha | criterio mae_paciente_vs_dummy en verde en la próxima evaluación | abierta |
| MIT-14 | Criterio auc_hta_140_paciente en rojo | tecnica | Llevar auc_hta_140_paciente a verde (valor actual: 0.590048878305552) | Rocha | criterio auc_hta_140_paciente en verde en la próxima evaluación | abierta |
| MIT-15 | Criterio privacidad_ids en rojo | documental | Llevar privacidad_ids a verde (valor actual: 2) | Hidalgo | criterio privacidad_ids en verde en la próxima evaluación | abierta |

## Durante el sandbox

| Id | Riesgo | Tipo | Acción | Responsable | Verificación | Estado |
|---|---|---|---|---|---|---|
| MIT-03 | Señal ruidosa que pasa la compuerta | monitoreo | Compuerta SQI; advertencia fuera de rango de entrenamiento | Rocha | tasa de rechazo por lote en sandbox <= 0.3 | abierta |
| MIT-04 | Cambio de dominio UCI -> quirófano -> ambulatorio | monitoreo | No usar fuera de UCI/quirófano; monitoreo de drift (PSI) en la Fase 5 | Rocha | features con PSI > 0.25 por lote en sandbox < 3.0 | abierta |
| MIT-16 | Criterio igualdad_oportunidad en amarillo | tecnica | Llevar igualdad_oportunidad a verde (valor actual: 0.1470588235294118) | Rocha | criterio igualdad_oportunidad en verde en la próxima evaluación | abierta |

## Antes de reentrenar

| Id | Riesgo | Tipo | Acción | Responsable | Verificación | Estado |
|---|---|---|---|---|---|---|
| MIT-08 | Falta de diversidad (edad y etnia) | datos | Declarar la limitación; validar en cohortes diversas antes de cualquier uso | Hidalgo | cociente de disparidad del MAE por paciente <= 1.25 | abierta |

## Restricciones de uso

- Ninguna.
