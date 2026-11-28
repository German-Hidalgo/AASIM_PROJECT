# Decisión go/no-go — Fase 5 AASIM

> Prueba de concepto académica. No apto para diagnóstico clínico.

- **Decisión propuesta:** NO_GO
- **Estado:** PROPUESTA (la firma no cita el hash de evidencia vigente)
- **Decisión final:** —
- **Hash de evidencia:** `426f0f50f5cb0145aab748f0340b107b8fd54d5955b864d692d37e2506b89084`
- **Techo regulatorio:** sandbox de investigación (replay, modo sombra); nunca uso clínico

| Criterio | Fuente | Bloqueante | Color | Valor |
|---|---|---|---|---|
| escalera_aprobo_modelo | fase4 | sí | rojo | None |
| mae_paciente_vs_dummy | fase4 | sí | amarillo | 0.9468141800608081 |
| auc_hta_140_paciente | fase4 | sí | rojo | 0.590048878305552 |
| privacidad_ids | fase4 | sí | rojo | 2 |
| reproducibilidad | fase4 | sí | verde | True |
| cobertura_intervalo_90 | fase4 | no | pendiente | None |
| disparidad_mae | fase4 | no | verde | 1.1793553650517632 |
| igualdad_oportunidad | fase4 | no | amarillo | 0.1470588235294118 |
| test_evaluado | fase5 | sí | pendiente | None |
| kappa_3clases_test | fase5 | no | pendiente | None |
| tasa_cruce_grave_test | fase5 | sí | pendiente | None |
| estratos_problema_test | fase5 | no | pendiente | None |
| discrepancia_parametros | fase5 | sí | verde | False |

## Motivos
- escalera_aprobo_modelo (BLOQUEANTE) en rojo (valor: None)
- mae_paciente_vs_dummy (BLOQUEANTE) en amarillo (valor: 0.9468141800608081)
- auc_hta_140_paciente (BLOQUEANTE) en rojo (valor: 0.590048878305552)
- privacidad_ids (BLOQUEANTE) en rojo (valor: 2)
- cobertura_intervalo_90 (no bloqueante) en pendiente (valor: None)
- igualdad_oportunidad (no bloqueante) en amarillo (valor: 0.1470588235294118)
- test_evaluado (BLOQUEANTE) en pendiente (valor: None)
- kappa_3clases_test (no bloqueante) en pendiente (valor: None)
- tasa_cruce_grave_test (BLOQUEANTE) en pendiente (valor: None)
- estratos_problema_test (no bloqueante) en pendiente (valor: None)
- Decisión propuesta: NO_GO. Techo regulatorio: sandbox de investigación (replay, modo sombra); nunca uso clínico.

## Cómo firmar
Copie el hash de evidencia en `config/aprobacion_fase5.json`, complete los tres
nombres, la fecha y la decisión aprobada (igual o más restrictiva que la propuesta)
y vuelva a correr `--fase 5 --pasos go_no_go`. Si la evidencia cambia, el hash
cambia y hay que volver a firmar.
