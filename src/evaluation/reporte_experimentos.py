from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.config_fase4 import (
    ConfigFase4,
    EntradaFaltanteError,
    a_json,
    cargar_abt_fase4,
    cargar_json,
    cargar_oof,
    escalon_seleccionado,
    guardar_json,
    leer_escalera,
)
from src.evaluation.registro import sha256_archivo, versiones_entorno
from src.modeling.config import _ROOT, SEMILLA_DEFAULT

TOLERANCIA = {"lineal": 1e-9, "lightgbm": 1e-6}
SEMILLAS_SENSIBILIDAD: tuple[int, ...] = (
    SEMILLA_DEFAULT,
    SEMILLA_DEFAULT + 1,
    SEMILLA_DEFAULT + 2,
    SEMILLA_DEFAULT + 3,
    SEMILLA_DEFAULT + 4,
)


def tabla_corridas(cfg: ConfigFase4) -> pd.DataFrame:
    from src.modeling.tracking import leer_registros

    df = leer_registros(cfg.fase3.log_dir)
    if df.empty:
        return df
    out = pd.DataFrame(
        {
            "id": df["id"],
            "fecha": df["fecha"],
            "fase": df["fase"] if "fase" in df else 3,
            "paso": df["paso"] if "paso" in df else "",
            "semilla": df["semilla"],
            "version_abt": df["version_abt"],
            "hash_codigo": df["hash_codigo"].fillna("").astype(str).str[:8],
        }
    )
    entornos = df["entorno"] if "entorno" in df else pd.Series([{}] * len(df))
    out["git_commit"] = [
        (e or {}).get("git_commit", "")[:8] if isinstance(e, dict) else "" for e in entornos
    ]
    out["git_sucio"] = [
        (e or {}).get("git_sucio", "") if isinstance(e, dict) else "" for e in entornos
    ]
    params = df["params"] if "params" in df else pd.Series([{}] * len(df))
    out["motivo_semilla"] = [
        (p or {}).get("motivo_semilla", "") if isinstance(p, dict) else "" for p in params
    ]
    metricas = df["metricas"] if "metricas" in df else pd.Series([{}] * len(df))
    out["metricas_clave"] = [
        ", ".join(f"{k}={v:.3g}" for k, v in list((m or {}).items())[:3] if isinstance(v, int | float))
        if isinstance(m, dict)
        else ""
        for m in metricas
    ]
    for c in ("fase", "paso"):
        out[c] = out[c].fillna(3 if c == "fase" else "")
    return out


def alertas(corridas: pd.DataFrame) -> list[dict[str, str]]:
    out = []
    for _, r in corridas.iterrows():
        if str(r.get("git_sucio")) == "True":
            out.append({"id": r["id"], "alerta": "git_sucio: el código no estaba comiteado"})
        if int(r["semilla"]) != SEMILLA_DEFAULT and not r.get("motivo_semilla"):
            out.append({"id": r["id"], "alerta": f"semilla {r['semilla']} sin params['motivo_semilla']"})
    return out


def configuracion(cfg: ConfigFase4) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nombre in ("config_fase3.json", "pipeline_fase3.json"):
        out[nombre] = cargar_json(cfg.fase3.out_base / nombre) or "pendiente"
    esc = leer_escalera(cfg)
    out["escalera"] = {
        "semilla": esc.get("semilla"),
        "n_pliegues": esc.get("n_pliegues"),
        "modelo_seleccionado": esc.get("modelo_seleccionado"),
        "hiperparametros": {r["id"]: r.get("hiperparametros") for r in esc.get("escalera", [])},
    }
    return out


def linaje(cfg: ConfigFase4) -> dict[str, Any]:
    from src.sqi.quality_assessment import SQIThresholds

    def _hash(p):
        return sha256_archivo(p) if p.is_file() else "pendiente"

    man_abt = cargar_json(cfg.fase3.abt_dir / "abt_manifest.json") or {}
    plan = cargar_json(_ROOT / "data/processed/pulsedb_muestra/plan_muestreo_resumen.json")
    return {
        "manifiesto_patient_wise_sha256": _hash(cfg.fase3.particion_dir / "manifiesto_patient_wise.json"),
        "certificado_patient_wise_sha256": _hash(cfg.fase3.particion_dir / "certificado_patient_wise.json"),
        "plan_muestreo_resumen": plan or "pendiente",
        "umbrales_compuerta_sqi": asdict(SQIThresholds()),
        "abt": {
            "version": man_abt.get("version", "pendiente"),
            "sha256": man_abt.get("sha256", "pendiente"),
            "n_filas": man_abt.get("n_filas"),
            "conteos_por_split": man_abt.get("conteos_por_split"),
        },
        "predicciones_oof_sha256": _hash(cfg.oof),
        "predicciones_test_sha256": _hash(cfg.test),
    }


def _mae_cv(dev: pd.DataFrame, oof_sel: pd.DataFrame, escalon: str, target: str, semilla: int,
            deterministico: bool) -> float:
    from src.modeling.escalera_modelos import ajustar_escalon, predecir_escalon
    from src.modeling.validacion_cruzada import mae_por_paciente

    maes = []
    sujetos = dev["subject_id"].astype(str)
    for k in sorted(oof_sel["pliegue"].dropna().unique()):
        val_s = set(oof_sel.loc[oof_sel["pliegue"] == k, "subject_id"])
        es_val = sujetos.isin(val_s)
        m = ajustar_escalon(escalon, dev.loc[~es_val], target=target, semilla=semilla + int(k),
                            deterministico=deterministico, verbose=False)
        v = dev.loc[es_val]
        maes.append(mae_por_paciente(v[target].to_numpy(float), predecir_escalon(m, v), v["subject_id"].astype(str).to_numpy()))
    return float(np.mean(maes))


def _mae_cv_semilla(dev: pd.DataFrame, escalon: str, target: str, semilla: int, n_pliegues: int) -> float:
    from src.modeling.escalera_modelos import ajustar_escalon, predecir_escalon
    from src.modeling.validacion_cruzada import (
        UMBRAL_HIPERTENSION,
        mae_por_paciente,
        pliegues_por_paciente,
    )

    sujetos = dev["subject_id"].astype(str).to_numpy()
    y = dev[target].to_numpy(float)
    estrato = {s: int(np.median(y[sujetos == s]) >= UMBRAL_HIPERTENSION) for s in set(sujetos)}
    maes = []
    for i, (tr, te) in enumerate(pliegues_por_paciente(sujetos, estrato, n_pliegues, semilla)):
        m = ajustar_escalon(escalon, dev.iloc[tr], target=target, semilla=semilla + i, verbose=False)
        maes.append(mae_por_paciente(y[te], predecir_escalon(m, dev.iloc[te]), sujetos[te]))
    return float(np.mean(maes))


def reproducibilidad(cfg: ConfigFase4, escalon: str, oof_sel: pd.DataFrame) -> dict[str, Any]:
    try:
        abt = cargar_abt_fase4(cfg)
    except (FileNotFoundError, ValueError) as exc:
        return {"estado": f"pendiente: {exc}", "reproducible": None}
    dev = abt[abt["split"].isin(["train", "val"])].reset_index(drop=True)
    target = cfg.fase3.target
    sem = int(leer_escalera(cfg).get("semilla", cfg.semilla))
    if escalon == "5_red_hibrida":
        return {"estado": "la red híbrida no se reentrena aquí (GPU, no determinista)", "reproducible": None}
    es_lgbm = escalon.startswith("4_lightgbm")
    tol = TOLERANCIA["lightgbm" if es_lgbm else "lineal"]
    a = _mae_cv(dev, oof_sel, escalon, target, sem, deterministico=True)
    b = _mae_cv(dev, oof_sel, escalon, target, sem, deterministico=True)
    n_pl = int(leer_escalera(cfg).get("n_pliegues", 5))
    maes_sem = [_mae_cv_semilla(dev, escalon, target, s, n_pl) for s in SEMILLAS_SENSIBILIDAD]
    out: dict[str, Any] = {
        "mae_corrida_1": a,
        "mae_corrida_2": b,
        "diferencia_abs": abs(a - b),
        "tolerancia": tol,
        "reproducible": bool(abs(a - b) < tol),
        "condiciones": "LightGBM con deterministic=True, num_threads=1" if es_lgbm else "Ridge/Dummy",
        "sensibilidad_semilla": {
            "semillas": list(SEMILLAS_SENSIBILIDAD),
            "maes": maes_sem,
            "media": float(np.mean(maes_sem)),
            "de": float(np.std(maes_sem, ddof=1)),
        },
    }
    fila = next(
        (r for r in leer_escalera(cfg).get("escalera", []) if r.get("id") == escalon), {}
    )
    if "mae_val_paciente" in fila and not es_lgbm:
        out["mae_escalera"] = fila["mae_val_paciente"]
        out["coincide_con_escalera"] = bool(abs(a - fila["mae_val_paciente"]) < 1e-3)
    return out


def escribir_md(rep: dict[str, Any], corridas: pd.DataFrame, ruta) -> None:
    from src.evaluation.config_fase4 import DECLARACION_REGULATORIA

    r = rep["reproducibilidad"]
    lineas = [
        "# Reporte de experimentos — Fase 4 AASIM",
        "",
        f"> {DECLARACION_REGULATORIA}",
        "",
        "## Reproducibilidad",
        f"- Reproducible: **{r.get('reproducible')}** (|ΔMAE| = {r.get('diferencia_abs')}, tolerancia {r.get('tolerancia')})",
    ]
    sem = r.get("sensibilidad_semilla")
    if sem:
        lineas.append(f"- Sensibilidad a la semilla: {sem['media']:.3f} ± {sem['de']:.3f} mmHg (5 semillas)")
    lineas += ["", "## Alertas"]
    if rep["alertas"]:
        lineas += [f"- <span style='color:red'>**{a['id']}**: {a['alerta']}</span>" for a in rep["alertas"]]
    else:
        lineas.append("- Ninguna.")
    lineas += ["", "## Entorno", "```", json.dumps(rep["entorno"], indent=2, ensure_ascii=False), "```", "",
               "## Corridas", ""]
    if corridas.empty:
        lineas.append("_Sin registros._")
    else:
        cols = ["id", "fecha", "fase", "paso", "semilla", "version_abt", "hash_codigo", "git_commit", "metricas_clave"]
        lineas.append("| " + " | ".join(cols) + " |")
        lineas.append("|" + "---|" * len(cols))
        for _, f in corridas.iterrows():
            lineas.append("| " + " | ".join(str(f[c]) for c in cols) + " |")
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")


def ejecutar(cfg: ConfigFase4, con_reproducibilidad: bool = True) -> tuple[dict[str, Any], pd.DataFrame]:
    cfg.preparar()
    oof = cargar_oof(cfg)
    escalon, origen = escalon_seleccionado(cfg, oof, con_origen=True)
    oof_sel = oof[oof["escalon"] == escalon].reset_index(drop=True)
    corridas = tabla_corridas(cfg)
    uv = _ROOT / "uv.lock"
    rep = {
        "escalon": escalon,
        "origen_seleccion": origen,
        "n_corridas": len(corridas),
        "corridas": a_json(corridas) if not corridas.empty else [],
        "configuracion": configuracion(cfg),
        "linaje": linaje(cfg),
        "entorno": {**versiones_entorno(), "uv_lock_sha256": sha256_archivo(uv) if uv.is_file() else None},
        "reproducibilidad": (
            reproducibilidad(cfg, escalon, oof_sel) if con_reproducibilidad else {"estado": "omitida", "reproducible": None}
        ),
        "alertas": alertas(corridas) if not corridas.empty else [],
    }
    return rep, corridas


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso
    from src.evaluation.tablas_latex import tabla_experimentos

    p = argparse.ArgumentParser(description="Fase 4 - Paso 2: reporte de experimentos")
    p.add_argument("--sin-reproducibilidad", action="store_true")
    args = p.parse_args(argv)
    cfg = ConfigFase4()
    try:
        rep, corridas = ejecutar(cfg, con_reproducibilidad=not args.sin_reproducibilidad)
    except EntradaFaltanteError as exc:
        print(f"ERROR: {exc}")
        return 1
    ruta = guardar_json(cfg.out_dir / "reporte_experimentos.json", rep)
    md = cfg.out_dir / "reporte_experimentos.md"
    escribir_md(rep, corridas, md)
    tabla = tabla_experimentos(cfg)
    r = rep["reproducibilidad"]
    registrar_paso(
        cfg,
        "reporte_exp",
        {"reproducible": r.get("reproducible"), "diferencia_abs": r.get("diferencia_abs")},
        {"semillas_sensibilidad": list(SEMILLAS_SENSIBILIDAD)},
        [ruta, md, tabla],
        hash_datos=sha256_archivo(cfg.oof),
    )
    print(f"[reporte_exp] {ruta} · reproducible = {r.get('reproducible')}")
    return 0 if r.get("reproducible") is not False else 1


if __name__ == "__main__":
    sys.exit(main())
