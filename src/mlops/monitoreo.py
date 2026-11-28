from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.config_fase4 import guardar_figura, plt_sin_pantalla
from src.evaluation.riesgos import cortes_psi, psi_con_cortes
from src.fase5.config_fase5 import ALERTA, ERROR, NO_APLICA, OK, ConfigFase5, cargar_json, escribir_json_atomico

UMBRALES_DEFAULT: dict[str, Any] = {
    "tamano_lote": 500,
    "min_ventanas_lote": 200,
    "psi_aviso": 0.10,
    "psi_alerta": 0.25,
    "min_features_psi_alerta": 3,
    "psi_pred_aviso": 0.10,
    "psi_pred_alerta": 0.25,
    "tasa_rechazo_base": 0.05,
    "factor_rechazo": 2.0,
    "tasa_rechazo_max": 0.30,
    "fuera_rango_max": 0.20,
    "latencia_p95_base_ms": 5.0,
    "factor_latencia": 3.0,
    "factor_mae": 1.2,
    "cobertura_min": 0.80,
    "sensibilidad_min": 0.80,
    "lotes_alerta_para_critico": 3,
    "min_positivos": 10,
}
NIVELES = ("ok", "aviso", "alerta", "critico")
ESPERADO: dict[str, bool] = {
    "base": False,
    "solo_vitaldb": True,
    "ruido": True,
    "calidad_baja": True,
    "sesgo_etiqueta": True,
}


def leer_umbrales(ruta: Path) -> dict[str, Any]:
    datos = cargar_json(ruta) or {}
    return {**UMBRALES_DEFAULT, **{k: v for k, v in datos.items() if k in UMBRALES_DEFAULT}}


def leer_jsonl(ruta: Path) -> list[dict[str, Any]]:
    ruta = Path(ruta)
    if not ruta.is_file():
        return []
    out = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea:
            out.append(json.loads(linea))
    return out


def cortes_de_referencia(ref_feature: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
    if ref_feature.get("cortes"):
        c = np.array([np.nan if v is None else v for v in ref_feature["cortes"]], dtype=float)
        c[0], c[-1] = -np.inf, np.inf
        props = ref_feature.get("proporciones")
        return c, (np.asarray(props, float) if props else None)
    c = np.unique(np.asarray(ref_feature.get("cuantiles") or [], dtype=float))
    if c.size < 2:
        return np.array([-np.inf, np.inf]), None
    c[0], c[-1] = -np.inf, np.inf
    return c, None


def referencia_prediccion(y_pred_oof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_pred_oof, float)
    y = y[np.isfinite(y)]
    c = cortes_psi(y)
    return c, np.histogram(y, c)[0] / max(y.size, 1)


def _nivel(*niveles: str) -> str:
    return max(niveles, key=NIVELES.index) if niveles else "ok"


def evaluar_lote(
    lote: pd.DataFrame,
    etiquetas: pd.DataFrame | None,
    referencia: dict[str, Any],
    ref_pred: tuple[np.ndarray, np.ndarray] | None,
    umbrales: dict[str, Any],
    base: dict[str, Any],
) -> dict[str, Any]:
    u = umbrales
    n = len(lote)
    out: dict[str, Any] = {"n_ventanas": n, "alertas": []}
    if n < u["min_ventanas_lote"]:
        out.update({"estado": "insuficiente", "nivel": "ok"})
        return out
    out["estado"] = "ok"
    niveles = []

    def _alerta(indicador: str, valor: Any, umbral: Any, nivel: str, accion: str) -> None:
        out["alertas"].append(
            {"indicador": indicador, "valor": valor, "umbral": umbral, "nivel": nivel, "accion_sugerida": accion}
        )
        niveles.append(nivel)

    feats = (
        pd.DataFrame([f if isinstance(f, dict) else {} for f in lote["features"]])
        if "features" in lote.columns
        else pd.DataFrame()
    )
    psis = {}
    for c, ref in (referencia.get("features") or {}).items():
        if c in feats.columns:
            cortes, props = cortes_de_referencia(ref)
            psis[c] = psi_con_cortes(cortes, pd.to_numeric(feats[c], errors="coerce").to_numpy(float), props)
    out["psi_features"] = psis
    altos = [c for c, v in psis.items() if v == v and v > u["psi_alerta"]]
    moderados = [c for c, v in psis.items() if v == v and v > u["psi_aviso"]]
    out["n_features_psi_alerta"] = len(altos)
    if len(altos) >= u["min_features_psi_alerta"]:
        _alerta("psi_entrada", len(altos), u["min_features_psi_alerta"], "alerta",
                "revisar el cambio de población; considerar reentrenar")
    elif moderados:
        _alerta("psi_entrada", len(moderados), u["psi_aviso"], "aviso", "vigilar")

    ok = lote["estado"] == "ok"
    if ref_pred is not None and ok.any():
        pp = psi_con_cortes(ref_pred[0], pd.to_numeric(lote.loc[ok, "sbp_pred_mmhg"], errors="coerce").to_numpy(float), ref_pred[1])
        out["psi_prediccion"] = pp
        if pp > u["psi_pred_alerta"]:
            _alerta("psi_prediccion", pp, u["psi_pred_alerta"], "alerta", "revisar la distribución de PAS predicha")
        elif pp > u["psi_pred_aviso"]:
            _alerta("psi_prediccion", pp, u["psi_pred_aviso"], "aviso", "vigilar")

    rechazo = float((~ok).mean())
    out["tasa_rechazo"] = rechazo
    lim_rech = min(u["factor_rechazo"] * u["tasa_rechazo_base"], u["tasa_rechazo_max"])
    if rechazo > lim_rech:
        _alerta("tasa_rechazo", rechazo, lim_rech, "alerta", "revisar sensores/colocación y la compuerta SQI")
    adv = lote.loc[ok, "advertencia"].fillna("").astype(str) if "advertencia" in lote.columns else pd.Series([], dtype=str)
    fuera = float(adv.str.contains("fuera_de_rango").mean()) if len(adv) else 0.0
    out["tasa_fuera_de_rango"] = fuera
    if fuera > u["fuera_rango_max"]:
        _alerta("fuera_de_rango", fuera, u["fuera_rango_max"], "alerta", "entradas fuera del rango de entrenamiento")
    if "latencia_ms" in lote.columns:
        p95 = float(np.nanpercentile(pd.to_numeric(lote["latencia_ms"], errors="coerce"), 95))
        out["latencia_p95_ms"] = p95
        lim_lat = u["factor_latencia"] * u["latencia_p95_base_ms"]
        if p95 > lim_lat:
            _alerta("latencia_p95", p95, lim_lat, "aviso", "revisar la carga del equipo")

    if etiquetas is not None and not etiquetas.empty and ok.any() and {"id_opaco", "win_index"} <= set(lote.columns):
        claves = ["id_opaco", "win_index"] + (["escenario"] if "escenario" in lote.columns and "escenario" in etiquetas.columns else [])
        m = lote.loc[ok, claves + ["sbp_pred_mmhg"]].merge(etiquetas[claves + ["sbp_real"]].drop_duplicates(claves), on=claves)
        if len(m):
            m = m.assign(err=(m["sbp_pred_mmhg"] - m["sbp_real"]).abs())
            pac = m.groupby("id_opaco").agg(mae=("err", "mean"), y=("sbp_real", "mean"), p=("sbp_pred_mmhg", "mean"))
            mae = float(pac["mae"].mean())
            out["mae_paciente"] = mae
            lim_mae = u["factor_mae"] * base["mae_oof"] if base.get("mae_oof") else None
            if lim_mae is not None and mae > lim_mae:
                _alerta("mae_paciente", mae, lim_mae, "critico", "suspender el sandbox y revisar el modelo")
            if base.get("q_90") is not None:
                cob = float((m["err"] <= base["q_90"]).groupby(m["id_opaco"]).mean().mean())
                out["cobertura"] = cob
                if cob < u["cobertura_min"]:
                    _alerta("cobertura", cob, u["cobertura_min"], "critico", "el intervalo ya no cubre: revisar")
            if base.get("corte") is not None:
                pos = pac["y"] >= 140
                if pos.sum() >= u["min_positivos"]:
                    sens = float((pac.loc[pos, "p"] >= base["corte"]).mean())
                    out["sensibilidad"] = sens
                    if sens < u["sensibilidad_min"]:
                        _alerta("sensibilidad", sens, u["sensibilidad_min"], "critico", "pérdida de sensibilidad del tamizaje")
    out["nivel"] = _nivel(*niveles)
    return out


def evaluar_monitoreo(
    predicciones: list[dict[str, Any]],
    etiquetas: list[dict[str, Any]],
    referencia: dict[str, Any],
    ref_pred: tuple[np.ndarray, np.ndarray] | None,
    umbrales: dict[str, Any],
    base: dict[str, Any],
) -> dict[str, Any]:
    df = pd.DataFrame(predicciones)
    et = pd.DataFrame(etiquetas) if etiquetas else None
    tam = int(umbrales["tamano_lote"])
    lotes = []
    seguidas = 0
    for k, i in enumerate(range(0, len(df), tam)):
        r = evaluar_lote(df.iloc[i : i + tam].reset_index(drop=True), et, referencia, ref_pred, umbrales, base)
        r["lote"] = k
        if r["nivel"] in ("alerta", "critico"):
            seguidas += 1
        else:
            seguidas = 0
        if seguidas >= umbrales["lotes_alerta_para_critico"] and r["nivel"] == "alerta":
            r["nivel"] = "critico"
            r["alertas"].append({"indicador": "alertas_sostenidas", "valor": seguidas,
                                 "umbral": umbrales["lotes_alerta_para_critico"], "nivel": "critico",
                                 "accion_sugerida": "evaluar disparador de reentrenamiento"})
        lotes.append(r)
    return {"lotes": lotes, "nivel_ultimo_lote": lotes[-1]["nivel"] if lotes else "ok", "n_lotes": len(lotes)}


def figuras(res: dict[str, Any], umbrales: dict[str, Any], figura_dir: Path) -> list[Path]:
    plt = plt_sin_pantalla()
    t = pd.DataFrame([{k: v for k, v in lo.items() if not isinstance(v, dict | list)} for lo in res["lotes"]])
    if t.empty:
        return []
    t["psi_max"] = [max((v for v in lo.get("psi_features", {}).values() if v == v), default=np.nan) for lo in res["lotes"]]
    rutas = []
    for col, nombre, lineas in (
        ("psi_max", "monitoreo_psi.png", (umbrales["psi_aviso"], umbrales["psi_alerta"])),
        ("tasa_rechazo", "monitoreo_rechazo.png", (umbrales["tasa_rechazo_max"],)),
        ("mae_paciente", "monitoreo_mae.png", ()),
    ):
        if col not in t.columns:
            continue
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(t["lote"], t[col], "o-")
        for v in lineas:
            ax.axhline(v, ls="--", color="C3", lw=1)
        ax.set_xlabel("Lote")
        ax.set_ylabel(col.replace("_", " "))
        ax.set_title(f"Monitoreo · {col.replace('_', ' ')}")
        rutas.append(guardar_figura(fig, figura_dir / nombre))
    return rutas


def validar_simulacion(
    cfg: ConfigFase5,
    ref: dict[str, Any],
    ref_pred: tuple[np.ndarray, np.ndarray] | None,
    umbrales: dict[str, Any],
    base: dict[str, Any],
) -> dict[str, Any]:
    dir_sim = cfg.monitoreo_dir / "simulacion"
    preds = leer_jsonl(dir_sim / "predicciones.jsonl")
    etiq = leer_jsonl(dir_sim / "etiquetas.jsonl")
    res: dict[str, Any] = {}
    for esc, debe_alertar in ESPERADO.items():
        p = [x for x in preds if x.get("escenario") == esc]
        e = [x for x in etiq if x.get("escenario") == esc]
        if not p:
            continue
        r = evaluar_monitoreo(p, e, ref, ref_pred, umbrales, dict(base))
        alerto = any(lo["nivel"] in ("alerta", "critico") for lo in r["lotes"])
        res[esc] = {
            "esperado_alerta": debe_alertar,
            "alerto": alerto,
            "detector_correcto": alerto == debe_alertar,
            "n_lotes": r["n_lotes"],
            "indicadores": sorted({a["indicador"] for lo in r["lotes"] for a in lo["alertas"]}),
        }
    return {
        "escenarios": res,
        "monitoreo_validado": bool(res) and all(v["detector_correcto"] for v in res.values()),
    }


def alertas_nuevas(
    alertas: list[dict[str, Any]], previas: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    ya = {(a.get("version"), a.get("lote"), a.get("indicador")) for a in previas}
    return [a for a in alertas if (a.get("version"), a.get("lote"), a.get("indicador")) not in ya]


def base_desde_proyecto(cfg: ConfigFase5) -> dict[str, Any]:
    from src.evaluation.estadistica import metricas_por_paciente
    from src.fase5.config_fase5 import cargar_conjuntos, cargar_parametros_congelados

    _, _, conj = cargar_conjuntos(cfg)
    par = cargar_parametros_congelados(cfg)
    corte = ((par.get("cortes") or {}).get("140") or {}).get(par.get("criterio_operativo", "sens_090"))
    return {
        "mae_oof": metricas_por_paciente(conj["dev"])["mae_paciente"],
        "q_90": par.get("q_90"),
        "corte": corte,
        "y_pred_oof": conj["dev"]["y_pred"].to_numpy(float),
    }


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso
    from src.fase5.config_fase5 import exigir_decision
    from src.mlops.registro_modelos import version_en_sandbox

    p = argparse.ArgumentParser(description="Fase 5 - Paso 8: monitoreo")
    p.add_argument("--escenario", type=str, default=None, help="filtra el registro por escenario")
    p.add_argument(
        "--simulacion",
        action="store_true",
        help="valida el detector con los escenarios simulados (no escribe alertas reales)",
    )
    args = p.parse_args(argv)
    cfg = ConfigFase5()
    permitido, motivo, _ = exigir_decision(cfg, "GO_CONDICIONAL")
    if not permitido:
        print(f"AVISO: no se monitorea: {motivo}")
        return NO_APLICA
    version = version_en_sandbox(cfg)
    if version is None:
        print("AVISO: no hay versión en sandbox.")
        return NO_APLICA
    ref = cargar_json(cfg.fase4.modelos_dir / version / "referencia_drift.json")
    if not ref:
        print("ERROR: el artefacto no trae referencia_drift.json")
        return ERROR
    umbrales = leer_umbrales(cfg.monitoreo_cfg)
    base = base_desde_proyecto(cfg)
    ref_pred = referencia_prediccion(base.pop("y_pred_oof"))
    if args.simulacion:
        cfg.preparar()
        val = validar_simulacion(cfg, ref, ref_pred, umbrales, base)
        ruta = escribir_json_atomico(cfg.out_dir / "monitoreo_simulacion.json", {"version": version, **val})
        registrar_paso(cfg.fase4, "monitoreo_simulacion", {"validado": val["monitoreo_validado"]},
                       {"version": version}, [ruta], fase=5)
        print(f"[monitoreo] simulación: detector validado = {val['monitoreo_validado']}")
        return OK if val["monitoreo_validado"] else ERROR
    preds = leer_jsonl(cfg.monitoreo_dir / "predicciones.jsonl")
    etiq = leer_jsonl(cfg.monitoreo_dir / "etiquetas.jsonl")
    if args.escenario:
        preds = [x for x in preds if x.get("escenario") == args.escenario]
        etiq = [x for x in etiq if x.get("escenario") == args.escenario]
    if not preds:
        print("AVISO: el registro del sandbox está vacío.")
        return NO_APLICA
    res = evaluar_monitoreo(preds, etiq, ref, ref_pred, umbrales, base)
    cfg.preparar()
    ahora = datetime.now(UTC).isoformat()
    alertas = [
        {"fecha_utc": ahora, "version": version, "lote": lo["lote"], **a}
        for lo in res["lotes"]
        for a in lo["alertas"]
    ]
    alertas = alertas_nuevas(alertas, leer_jsonl(cfg.monitoreo_dir / "alertas.jsonl"))
    if alertas:
        from src.serving.servidor import RegistroPredicciones

        RegistroPredicciones(cfg.monitoreo_dir / "alertas.jsonl").escribir(alertas)
    ruta = escribir_json_atomico(cfg.out_dir / "monitoreo_resumen.json",
                                 {"version": version, "umbrales": umbrales, "base": base, **res})
    figs = figuras(res, umbrales, cfg.figura_dir)
    registrar_paso(cfg.fase4, "monitoreo", {"n_lotes": res["n_lotes"], "n_alertas": len(alertas)},
                   {"version": version, "escenario": args.escenario}, [ruta, *figs], fase=5)
    print(f"[monitoreo] {res['n_lotes']} lotes · último: {res['nivel_ultimo_lote']}")
    return ALERTA if res["nivel_ultimo_lote"] in ("alerta", "critico") else OK


if __name__ == "__main__":
    sys.exit(main())
