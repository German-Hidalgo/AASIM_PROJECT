from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.serving.esquemas import generar_esquema_entrada, generar_esquema_salida

DECLARACION = "Prueba de concepto académica. No apto para diagnóstico clínico."
VERSION_INICIAL = "1.0.0"
SIN_MODELO_APROBADO = 3
NOMBRE_MODELO = "aasim_pas"


def _escribir_json(ruta: Path, datos: dict[str, Any]) -> None:
    from src.evaluation.config_fase4 import a_json

    ruta.write_text(json.dumps(a_json(datos), indent=2, ensure_ascii=False), encoding="utf-8")


def _version_tupla(v: str) -> tuple[int, int, int]:
    a, b, c = (int(x) for x in v.split("."))
    return a, b, c


def ultima_version(dir_modelos: Path) -> str | None:
    dir_modelos = Path(dir_modelos)
    if not dir_modelos.is_dir():
        return None
    versiones = []
    for d in dir_modelos.iterdir():
        try:
            if (d / "manifiesto.json").is_file():
                versiones.append(_version_tupla(d.name))
        except ValueError:
            continue
    if not versiones:
        return None
    return ".".join(str(x) for x in max(versiones))


def siguiente_version(
    dir_modelos: Path,
    columnas: list[str],
    hash_datos: str,
    parametros: dict[str, Any],
) -> str:
    ultima = ultima_version(dir_modelos)
    if ultima is None:
        return VERSION_INICIAL
    man = json.loads((Path(dir_modelos) / ultima / "manifiesto.json").read_text(encoding="utf-8"))
    may, men, par = _version_tupla(ultima)
    if list(man.get("columnas", [])) != list(columnas):
        return f"{may + 1}.0.0"
    if man.get("hash_datos", "") != hash_datos:
        return f"{may}.{men + 1}.0"
    from src.evaluation.config_fase4 import a_json

    if man.get("parametros_inferencia", {}) != a_json(parametros):
        return f"{may}.{men}.{par + 1}"
    return ultima


def model_card(
    version: str,
    escalon: str,
    columnas: list[str],
    metricas_oof: dict[str, Any] | None,
    metricas_test: dict[str, Any] | None,
    parametros: dict[str, Any],
    origen_modelo: str,
) -> str:

    def _fmt(m: dict[str, Any] | None) -> str:
        if not m:
            return "_pendiente_"
        filas = []
        for k, v in m.items():
            if isinstance(v, dict) and {"est", "li", "ls"} <= set(v):
                filas.append(f"| {k} | {v['est']:.3f} | [{v['li']:.3f}, {v['ls']:.3f}] |")
            elif isinstance(v, int | float) and v == v:
                filas.append(f"| {k} | {float(v):.3f} | |")
        if not filas:
            return "_pendiente_"
        return "| Métrica | Valor | IC 95 % |\n|---|---|---|\n" + "\n".join(filas)

    cortes = parametros.get("cortes_decision") or {}
    return f"""# Model card — AASIM PAS {version}

> **{DECLARACION}**

## Modelo
- Escalón: `{escalon}` (elegido por la escalera de la Fase 3).
- Origen del ajuste: {origen_modelo}.
- Entradas: {len(columnas)} características de una ventana de 10 s de ECG + PPG
  (ver `esquema_entrada.json`). La ventana debe superar la compuerta de calidad
  (`quality_flag == 0`).
- Salida: PAS estimada (mmHg), intervalo del 90 % (± {parametros.get('q_90', 'pendiente')} mmHg),
  probabilidad de HTA (≥ 140 y ≥ 130 mmHg) y categoría.

## Uso previsto
Investigación académica sobre estimación de presión arterial sistólica sin manguito
a partir de ECG y PPG.

## Usos NO previstos
- Diagnóstico de hipertensión o de cualquier otra condición.
- Decisiones terapéuticas o de dosificación.
- Pacientes pediátricos (los datos son de adultos).
- Pacientes con arritmias significativas (fibrilación auricular, extrasístoles frecuentes).
- Monitoreo ambulatorio o domiciliario (los datos vienen de UCI y quirófano).

## Datos
- PulseDB v2.0 (MIMIC-III: UCI; VitalDB: quirófano). Segmentos de 10 s a 125 Hz;
  etiqueta = PAS invasiva del segmento.
- Partición por paciente (70/15/15); unos 20 segmentos útiles por paciente.
- Edad, sexo y fuente disponibles; **etnia no disponible** en PulseDB.

## Métricas (por paciente)
### Validación cruzada fuera de pliegue (dev = train + val)
{_fmt(metricas_oof)}

### Test congelado (evaluado una sola vez, R4)
{_fmt(metricas_test)}

## Umbrales de decisión congelados (ajustados con OOF)
```
{json.dumps(cortes, indent=2, ensure_ascii=False)}
```

## Limitaciones
- La estabilidad medida es de minutos u horas dentro de un registro, no de días o semanas.
- Cambio de dominio UCI -> quirófano -> ambulatorio no validado (ver `riesgos_fase4.md`).
- Las referencias AAMI/ISO 81060-2 y BHS se usan solo como marco: son normas para
  dispositivos de manguito, no para estimadores sin manguito.
- Regresión a la media: tiende a subestimar la PAS alta y sobreestimar la baja.

## Declaración regulatoria
{DECLARACION}
"""


def empaquetar(
    dir_modelos: Path,
    artefacto: dict[str, Any],
    train: pd.DataFrame,
    parametros: dict[str, Any],
    version: str | None = None,
    metricas_oof: dict[str, Any] | None = None,
    metricas_test: dict[str, Any] | None = None,
    hash_datos: str = "",
    referencia_drift: dict[str, Any] | None = None,
    origen_modelo: str = "desconocido",
    extra_manifiesto: dict[str, Any] | None = None,
    sobrescribir: bool = False,
    extra_archivos: dict[str, dict[str, Any]] | None = None,
) -> Path:
    import joblib

    from src.evaluation.registro import hash_codigo, sha256_archivo, versiones_entorno

    columnas = list(artefacto["columnas"])
    umbrales = tuple(parametros.get("umbrales_hta", (140.0, 130.0)))
    version = version or siguiente_version(dir_modelos, columnas, hash_datos, parametros)
    destino = Path(dir_modelos) / version
    if (destino / "manifiesto.json").exists() and not sobrescribir:
        raise FileExistsError(
            f"La versión {version} ya existe en {destino}; use otra versión."
        )
    destino.mkdir(parents=True, exist_ok=True)

    joblib.dump(artefacto, destino / "modelo.joblib")
    _escribir_json(destino / "esquema_entrada.json", generar_esquema_entrada(train, columnas))
    _escribir_json(destino / "esquema_salida.json", generar_esquema_salida(umbrales))
    _escribir_json(destino / "parametros_inferencia.json", parametros)
    if referencia_drift is not None:
        _escribir_json(destino / "referencia_drift.json", referencia_drift)
    for nombre, contenido in (extra_archivos or {}).items():
        if "/" in nombre or nombre == "manifiesto.json" or not nombre.endswith(".json"):
            raise ValueError(f"Nombre de archivo extra inválido: {nombre!r}")
        _escribir_json(destino / nombre, contenido)
    (destino / "model_card.md").write_text(
        model_card(
            version,
            str(artefacto.get("escalon", "")),
            columnas,
            metricas_oof,
            metricas_test,
            parametros,
            origen_modelo,
        ),
        encoding="utf-8",
    )

    archivos = sorted(
        f.name for f in destino.iterdir() if f.is_file() and f.name != "manifiesto.json"
    )
    entorno = versiones_entorno()
    raiz = Path(__file__).resolve().parents[2]
    uv_lock = raiz / "uv.lock"
    manifiesto = {
        "nombre": NOMBRE_MODELO,
        "version": version,
        "fecha_utc": datetime.now(UTC).isoformat(),
        "declaracion_regulatoria": DECLARACION,
        "escalon": artefacto.get("escalon"),
        "columnas": columnas,
        "origen_modelo": origen_modelo,
        "sha256": {nombre: sha256_archivo(destino / nombre) for nombre in archivos},
        "hash_codigo": hash_codigo(),
        "git_commit": entorno.get("git_commit", ""),
        "hash_datos": hash_datos,
        "sha256_uv_lock": sha256_archivo(uv_lock) if uv_lock.is_file() else None,
        "parametros_inferencia": parametros,
        "metricas_oof": metricas_oof,
        "metricas_test": metricas_test,
        "entorno": entorno,
        **(extra_manifiesto or {}),
    }
    _escribir_json(destino / "manifiesto.json", manifiesto)
    return destino


def _parametros_inferencia(cfg: Any, oof_sel: pd.DataFrame) -> dict[str, Any]:
    from src.evaluation.config_fase4 import cargar_json
    from src.evaluation.validez_clinica import cortes_por_umbral, leer_costos
    from src.evaluation.validez_tecnica import parametros_incertidumbre
    from src.modeling.config import CLASES_SBP_BORDES
    from src.sqi.quality_assessment import SQIThresholds

    tec = cargar_json(cfg.out_dir / "validez_tecnica.json") or {}
    clin = cargar_json(cfg.out_dir / "validez_clinica.json") or {}
    inc = tec.get("parametros_inferencia") or parametros_incertidumbre(
        oof_sel, alfa=cfg.alfa
    )
    costos = leer_costos(cfg.costos)
    cortes = clin.get("cortes_congelados") or cortes_por_umbral(
        oof_sel, cfg.umbrales_hta, costos, nivel="paciente"
    )
    cortes_ventana = clin.get("cortes_congelados_ventana") or cortes_por_umbral(
        oof_sel, cfg.umbrales_hta, costos, nivel="ventana"
    )
    return {
        "sigma_residuos": inc["sigma_residuos"],
        "q_90": inc["q_90"],
        "modo_conformal": inc.get("modo_conformal", "ponderado_por_ventana"),
        "alfa": cfg.alfa,
        "umbrales_hta": list(cfg.umbrales_hta),
        "cortes_decision": cortes,
        "nivel_cortes": "paciente",
        "cortes_decision_ventana": cortes_ventana,
        "bordes_categoria": [CLASES_SBP_BORDES[1], CLASES_SBP_BORDES[2]],
        "compuerta_sqi": asdict(SQIThresholds()),
        "origen_parametros": {
            "incertidumbre": "validez_tecnica.json" if tec else "calculado_desde_oof",
            "cortes": "validez_clinica.json" if clin else "calculado_desde_oof",
        },
    }


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.config_fase4 import (
        ORIGEN_ESCALERA,
        ConfigFase4,
        EntradaFaltanteError,
        cargar_json,
        cargar_oof,
        escalon_seleccionado,
    )
    from src.evaluation.estadistica import metricas_por_paciente
    from src.evaluation.registro import registrar_paso, sha256_archivo
    from src.evaluation.riesgos import referencia_drift
    from src.modeling.config import ConfigFase3
    from src.modeling.escalera_modelos import ajustar_escalon

    p = argparse.ArgumentParser(description="Fase 4 - Paso 4: empaqueta el modelo AASIM")
    p.add_argument("--version", type=str, default=None, help="por defecto, automática")
    p.add_argument("--semilla", type=int, default=None)
    p.add_argument(
        "--permitir-sin-seleccion",
        action="store_true",
        help="empaqueta aunque la escalera no haya aprobado ningún modelo (solo pruebas)",
    )
    args = p.parse_args(argv)

    cfg = ConfigFase4() if args.semilla is None else ConfigFase4(
        semilla=args.semilla, fase3=ConfigFase3(semilla=args.semilla)
    )
    cfg.preparar()
    try:
        oof = cargar_oof(cfg)
    except EntradaFaltanteError as exc:
        print(f"ERROR: {exc}")
        return 1
    escalon, origen_sel = escalon_seleccionado(cfg, oof, con_origen=True)
    if origen_sel != ORIGEN_ESCALERA and not args.permitir_sin_seleccion:
        print(
            "AVISO: la escalera no aprobó ningún modelo; no se empaqueta "
            "(use --permitir-sin-seleccion solo para pruebas)."
        )
        return SIN_MODELO_APROBADO
    if escalon == "5_red_hibrida":
        print(
            "ERROR: la red híbrida no se empaqueta con este artefacto tabular "
            "(sus pesos quedan en results/modeling/fase3/modelo_final)."
        )
        return 1
    oof_sel = oof[oof["escalon"] == escalon].reset_index(drop=True)

    from src.modeling.abt import cargar_abt

    abt = cargar_abt(cfg.fase3.abt_dir)
    train = abt[abt["split"] == "train"].reset_index(drop=True)
    dev = abt[abt["split"].isin(["train", "val"])].reset_index(drop=True)

    ruta_final = cfg.modelo_final / "modelo.joblib"
    cert = cargar_json(cfg.test_final) or {}
    if ruta_final.is_file():
        import joblib

        if cert.get("sha256_modelo") and cert["sha256_modelo"] != sha256_archivo(ruta_final):
            print("ERROR: modelo_final/modelo.joblib no coincide con test_final.json.")
            return 1
        artefacto = joblib.load(ruta_final)
        origen = "cierre de la Fase 3 (train+val), sellado en test_final.json"
    else:
        print("AVISO: no hay modelo_final del cierre; se ajusta el escalón sobre dev.")
        m = ajustar_escalon(escalon, dev, target=cfg.fase3.target, semilla=cfg.semilla)
        artefacto = {
            "pipeline": m.pipeline,
            "estimador": m.estimador,
            "columnas": m.columnas,
            "escalon": escalon,
            "semilla": cfg.semilla,
            "target": cfg.fase3.target,
            "n_arboles": m.n_arboles,
        }
        origen = "ajustado sobre dev (train+val) sin cierre de test"

    if origen_sel != ORIGEN_ESCALERA:
        origen += " · ATENCIÓN: NO aprobado por la escalera (ningún escalón cumplió)"
    parametros = _parametros_inferencia(cfg, oof_sel)
    metricas_oof = metricas_por_paciente(oof_sel)
    metricas_test = cert.get("metricas_modelo_test")
    hash_datos = sha256_archivo(cfg.oof)
    destino = empaquetar(
        cfg.modelos_dir,
        artefacto,
        train,
        parametros,
        version=args.version,
        metricas_oof=metricas_oof,
        metricas_test=metricas_test,
        hash_datos=hash_datos,
        referencia_drift=referencia_drift(train, list(artefacto["columnas"])),
        origen_modelo=origen,
        extra_manifiesto={"origen_seleccion": origen_sel},
    )
    tam = sum(f.stat().st_size for f in destino.iterdir() if f.is_file())
    from src.evaluation.config_fase4 import guardar_json

    resumen = guardar_json(
        cfg.out_dir / "empaquetado.json",
        {
            "version": destino.name,
            "ruta": str(destino),
            "escalon": escalon,
            "origen_modelo": origen,
            "origen_seleccion": origen_sel,
            "tamano_artefacto_bytes": tam,
            "parametros_inferencia": parametros,
            "metricas_oof": metricas_oof,
        },
    )
    registrar_paso(
        cfg,
        "empaquetar",
        {"tamano_artefacto_bytes": tam, **metricas_oof},
        {"version": destino.name, "escalon": escalon},
        [resumen, *sorted(destino.iterdir())],
        hash_datos=hash_datos,
    )
    print(f"[empaquetar] artefacto {destino.name} en {destino}")
    print(f"[empaquetar] {DECLARACION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
