# Matriz de riesgos — Fase 4 AASIM

> Prueba de concepto académica. No apto para diagnóstico clínico.

Probabilidad y severidad en escala 1–3. La evidencia sale de los JSON de la Fase 4.

| Riesgo | Categoría | P | S | Evidencia | Mitigación | Responsable | Estado |
|---|---|---|---|---|---|---|---|
| Uso diagnóstico fuera de alcance | Regulatorio | 2 | 3 | MAE paciente OOF 18.72 mmHg; prueba de concepto | Declaración regulatoria en todas las salidas; model card con usos no previstos | Hidalgo | mitigado parcialmente |
| Subestimación de la HTA severa | Clínico | 3 | 3 | error medio a PAS >= 160: -36.24 mmHg (regresión a la media) | Corte de tamizaje con sensibilidad >= 0.90; confirmación con manguito | Rocha | abierto |
| Señal ruidosa que pasa la compuerta | Robustez | 2 | 2 | sin aumento > 30 % del MAE a 10 dB | Compuerta SQI; advertencia fuera de rango de entrenamiento | Rocha | vigilado |
| Cambio de dominio UCI -> quirófano -> ambulatorio | Dominio | 3 | 3 | brechas fuera de fuente 1.16, 0.43 mmHg; AUC adversarial 1.00 | No usar fuera de UCI/quirófano; monitoreo de drift (PSI) en la Fase 5 | Rocha | abierto |
| Reidentificación | Privacidad | 1 | 3 | IDs originales encontrados: 0; combinaciones < 5 pacientes: 0 | Solo SUBJ-xxxxx; supresión de celdas < 5; tabla de correspondencia fuera de git | Hidalgo | mitigado |
| Artefacto alterado | Seguridad | 1 | 3 | pendiente: corra --fase 4 --pasos empaquetar | sha256 por archivo verificado antes de cargar; joblib solo desde rutas propias | Rocha | mitigado |
| Desviación entre entrenamiento e inferencia | Ingeniería | 2 | 2 | modo de extremo a extremo reutiliza process_window + extraer_ecg_ppg (test automático) | Mismas funciones de features; esquema de entrada con rangos de train | Rocha | mitigado |
| Falta de diversidad (edad y etnia) | Equidad | 3 | 2 | PulseDB no registra etnia; equidad por edad/sexo/fuente en explicabilidad.json | Declarar la limitación; validar en cohortes diversas antes de cualquier uso | Hidalgo | abierto |
