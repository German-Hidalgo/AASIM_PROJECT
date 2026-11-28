# Reporte de experimentos — Fase 4 AASIM

> Prueba de concepto académica. No apto para diagnóstico clínico.

## Reproducibilidad
- Reproducible: **True** (|ΔMAE| = 0.0, tolerancia 1e-06)
- Sensibilidad a la semilla: 18.811 ± 0.081 mmHg (5 semillas)

## Alertas
- <span style='color:red'>**exp-20261119T012040-504ee3bc**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T012040-f2d1ea39**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T021533-2a737562**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T022049-0ad6fb31**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T022106-568b776f**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T022256-672f0f0e**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T022353-01e3da6f**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T022454-b649d70a**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T022454-d0b08b39**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T022455-24791711**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T022750-f21636c1**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T023040-8292614c**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T023040-5b4710de**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T023041-d18f43f6**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T023041-7953003f**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T023050-0527cbea**: git_sucio: el código no estaba comiteado</span>
- <span style='color:red'>**exp-20261119T023051-28baed1d**: git_sucio: el código no estaba comiteado</span>

## Entorno
```
{
  "numpy": "2.5.2",
  "pandas": "3.0.6",
  "scipy": "1.18.1",
  "scikit-learn": "1.9.1",
  "lightgbm": "4.7.0",
  "torch": "2.14.1",
  "jsonschema": "4.26.0",
  "python": "3.13.16",
  "sistema": "Linux-7.2.15-76070215-generic-x86_64-with-glibc2.39",
  "git_commit": "b2f405664f192826244ea52bc0e8b019c92890d4",
  "git_sucio": "True",
  "uv_lock_sha256": "07355fe18d5d8377ff746617a8a1198f0dcbe069de351a9861f27d18aab41deb"
}
```

## Corridas

| id | fecha | fase | paso | semilla | version_abt | hash_codigo | git_commit | metricas_clave |
|---|---|---|---|---|---|---|---|---|
| exp-20261119T012040-504ee3bc | 2026-11-19T01:20:40.216098+00:00 | 5 | tablas_f5 | 20260920 | 1.1.0 | 3da4712e | b2f40566 |  |
| exp-20261119T012040-f2d1ea39 | 2026-11-19T01:20:40.614757+00:00 | 5 | tablas_f5 | 20260920 | 1.1.0 | 3da4712e | b2f40566 |  |
| exp-20261119T021533-2a737562 | 2026-11-19T02:15:33.140687+00:00 | 4 | reporte_exp | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | diferencia_abs=0, reproducible=1 |
| exp-20261119T022049-0ad6fb31 | 2026-11-19T02:20:49.181381+00:00 | 4 | curvas | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | auc_140_paciente_dev=0.598 |
| exp-20261119T022106-568b776f | 2026-11-19T02:21:06.004165+00:00 | 4 | validez_tec | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | q_90=37.3, sigma=23.3 |
| exp-20261119T022256-672f0f0e | 2026-11-19T02:22:56.489043+00:00 | 4 | validez_clin | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | cortes.130.costo_min=115, cortes.130.sens_090=120, cortes.130.youden=125 |
| exp-20261119T022353-01e3da6f | 2026-11-19T02:23:53.540896+00:00 | 4 | explicabilidad | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | equidad_dev.cumple_disparidad=1, equidad_dev.cumple_igualdad_oportunidad=1, equidad_dev.max_cociente_disparidad=1.15 |
| exp-20261119T022454-b649d70a | 2026-11-19T02:24:54.013840+00:00 | 4 | riesgos | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | n_ids_encontrados=2 |
| exp-20261119T022454-d0b08b39 | 2026-11-19T02:24:54.616346+00:00 | 4 | tablas | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | n_amarillo=1, n_pendiente=1, n_rojo=3 |
| exp-20261119T022455-24791711 | 2026-11-19T02:24:55.034061+00:00 | 4 | tablas | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | n_amarillo=1, n_pendiente=1, n_rojo=3 |
| exp-20261119T022750-f21636c1 | 2026-11-19T02:27:50.841959+00:00 | 5 | estratificacion | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | n_estratos_problema=2 |
| exp-20261119T023040-8292614c | 2026-11-19T02:30:40.360821+00:00 | 5 | clasificacion | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 |  |
| exp-20261119T023040-5b4710de | 2026-11-19T02:30:40.892253+00:00 | 5 | go_no_go | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | decision_NO_GO=1 |
| exp-20261119T023041-d18f43f6 | 2026-11-19T02:30:41.232543+00:00 | 5 | mitigacion | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | n_acciones=15, n_restricciones=0 |
| exp-20261119T023041-7953003f | 2026-11-19T02:30:41.752856+00:00 | 5 | linaje | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 | integro=0 |
| exp-20261119T023050-0527cbea | 2026-11-19T02:30:50.958452+00:00 | 5 | tablas_f5 | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 |  |
| exp-20261119T023051-28baed1d | 2026-11-19T02:30:51.310167+00:00 | 5 | tablas_f5 | 20260920 | 1.1.0 | 42d1ad00 | b2f40566 |  |
