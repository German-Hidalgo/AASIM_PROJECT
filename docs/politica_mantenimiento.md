# Política de mantenimiento, gobernanza y auditoría — AASIM (Fase 5)

> Prueba de concepto académica. No apto para diagnóstico clínico. Techo regulatorio:
> sandbox de investigación (replay, modo sombra); nunca uso clínico.

Esta política no fija números propios. Todos los umbrales se citan **desde** los
archivos de configuración, que son la única fuente:

- `config/reglas_go_no_go.json`: criterios bloqueantes y no bloqueantes del go/no-go.
- `config/monitoreo_fase5.json`: umbrales de drift, rechazo, latencia y desempeño, el
  tamaño de lote, el plazo máximo sin revisión (`dias_max_sin_revision`) y la fracción
  de datos nuevos que dispara un reentrenamiento (`fraccion_datos_nuevos`).

## 1. Roles

| Rol | Persona | Responsabilidades |
|---|---|---|
| Validación clínica | Buitrago | Firma el go/no-go; revisa los estratos problema y las restricciones de uso. |
| Ingeniería TI | Rocha | Monitoreo, promoción de versiones (`registro_modelos --promover`), CI. |
| Ética, privacidad y calidad | Hidalgo | Firma el go/no-go; auditoría de privacidad; custodia de los registros y de la tabla restringida. |

## 2. Ciclo

1. **Monitoreo continuo** en el sandbox (`python -m src.mlops.monitoreo`). Código de
   salida 4 = el último lote está en alerta o crítico.
2. **Revisión mensual** de `build/monitoreo/alertas.jsonl`. Las alertas se cierran
   añadiendo una línea `{"tipo": "cierre", "id_alerta": ...}`, nunca borrando.
3. **Auditoría trimestral**: `python -m src.mlops.reentrenamiento --auditoria`.

## 3. Checklist de auditoría trimestral

Lo genera `reentrenamiento.py --auditoria` en `results/evaluation/fase5/auditoria_<fecha>.json`
(si ya existe uno ese día, se añade un sufijo: nunca se sobrescribe).

1. Linaje íntegro (`src/mlops/linaje.py`).
2. Escaneo de IDs originales = 0 (`escanear_ids`).
3. Tabla restringida fuera de git (`.gitignore` y `git ls-files`).
4. Registro de experimentos sin huecos (fechas monótonas, sin líneas inválidas).
5. Una sola versión en sandbox.
6. Firma vigente que coincide con el hash de evidencia.
7. Alertas sin cerrar.

## 4. Reentrenamiento

`python -m src.mlops.reentrenamiento` evalúa los disparadores y escribe
`solicitud_reentrenamiento.json`. **No reentrena**: decide un humano. Disparadores:
alerta crítica; drift de entrada sostenido (`lotes_psi_sostenido` lotes seguidos);
datos nuevos etiquetados (`fraccion_datos_nuevos` de la cohorte de train); plazo
vencido (`dias_max_sin_revision`).

Todo reentrenamiento debe cumplir (`verificar_politica_reentrenamiento`):

1. un **test nuevo**, nunca usado por ninguna versión anterior (regla R4);
2. repetir la Fase 4 completa y el go/no-go de la Fase 5, con firma nueva;
3. subir la versión MENOR (datos nuevos) o MAYOR (features nuevas), nunca PARCHE;
4. linaje íntegro;
5. ningún estrato demográfico (sexo, edad, fuente) empeora más de 2 mmHg sin una
   justificación en las observaciones de la firma.

## 5. Promoción (CD)

No hay despliegue automático. La "entrega" es `registro_modelos --promover <versión>`,
que solo un humano ejecuta localmente tras una decisión firmada, y que exige linaje
íntegro y que el manifiesto de esa versión sea el que se usó como evidencia.

## 6. Retiro

Se archiva la versión en sandbox (`registro_modelos --archivar`) si hay una alerta
crítica sostenida, una decisión `NO_GO` en una revisión o el fin del proyecto.

## 7. Registros

Todo es append-only: `experimentos.jsonl`, `alertas.jsonl`, `predicciones.jsonl`,
`etiquetas.jsonl` y `auditoria_*.json`. Nada se borra; para corregir, se añade una
línea nueva. El registro del sandbox nunca guarda `subject_id`, solo un `id_opaco`.
