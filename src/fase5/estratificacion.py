from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.config_fase4 import guardar_figura, plt_sin_pantalla
from src.evaluation.estadistica import (
    agregar_por_paciente,
    bootstrap_por_paciente,
    ic_a_dict,
    metricas_por_paciente,
)
from src.evaluation.explicabilidad import tabla_pacientes
from src.evaluation.validez_clinica import matriz_confusion, metricas_operativas
from src.evaluation.validez_tecnica import cobertura
from src.fase5.config_fase5 import (
    ERROR,
    OK,
    ConfigFase5,
    EntradaFaltanteError,
    cargar_conjuntos,
    cargar_parametros_congelados,
    escribir_json_atomico,
)

VARIABLES_DEMOGRAFICAS: tuple[str, ...] = ("sexo", "edad", "fuente", "estrato_pas", "estado_hta")
VARIABLES_TECNICAS: tuple[str, ...] = ("calidad_senal", "frecuencia_cardiaca", "ppg_completo")
CRUCES: tuple[tuple[str, str], ...] = (("fuente", "sexo"), ("fuente", "edad"))
UMBRAL_HTA: float = 140.0
COLUMNAS_FC: tuple[str, ...] = ("feat_ecg_picos_lpm", "hr_bpm")


def estado_estrato(n: int, cfg: ConfigFase5) -> str:
    if n < cfg.min_celda_publicable:
        return "suprimido"
    if n < cfg.min_pacientes_estrato:
        return "insuficiente"
    return "ok"


def cortes_terciles(valores_dev: pd.Series) -> np.ndarray | None:
    v = pd.to_numeric(valores_dev, errors="coerce").dropna()
    if v.nunique() < 3:
        return None
    _, bins = pd.qcut(v, q=3, retbins=True, duplicates="drop")
    bins = np.asarray(bins, dtype=float)
    bins[0], bins[-1] = -np.inf, np.inf
    return bins


def aplicar_terciles(valores: pd.Series, bins: np.ndarray) -> pd.Series:
    cod = pd.cut(pd.to_numeric(valores, errors="coerce"), bins=bins, include_lowest=True, labels=False)
    nombres = {0: "T1 (baja)", 1: "T2 (media)", 2: "T3 (alta)"}
    return cod.map(lambda c: nombres.get(int(c), f"T{int(c) + 1}") if c == c else np.nan)


def variables_tecnicas(
    conjuntos: dict[str, pd.DataFrame | None], cfg: ConfigFase5
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    from src.evaluation.config_fase4 import cargar_abt_fase4, unir_con_abt

    try:
        abt = cargar_abt_fase4(cfg.fase4)
    except (FileNotFoundError, ValueError) as exc:
        return {}, {"estado": f"pendiente: {exc}"}
    por_conj: dict[str, pd.DataFrame] = {}
    info: dict[str, Any] = {"estado": "ok"}
    medianas_sqi: dict[str, pd.Series] = {}
    for nombre, df in conjuntos.items():
        if df is None:
            continue
        d = unir_con_abt(df, abt)
        g = d.groupby("subject_id")
        t = pd.DataFrame(index=sorted(d["subject_id"].unique()))
        if "sqi_composite" in d.columns:
            medianas_sqi[nombre] = g["sqi_composite"].median()
        col_fc = next((c for c in COLUMNAS_FC if c in d.columns), None)
        fc = None
        if col_fc is not None:
            fc = g[col_fc].median()
        elif "feat_hrv_mean_nn_ms" in d.columns:
            fc = 60_000.0 / g["feat_hrv_mean_nn_ms"].median()
        if fc is not None:
            t["frecuencia_cardiaca"] = pd.cut(
                fc, [-np.inf, 60, 100, np.inf], labels=["<60", "60-100", ">=100"], right=False
            ).astype(str).replace("nan", np.nan)
        cols_pat = [c for c in d.columns if c.startswith("feat_pat_")]
        if cols_pat:
            completo = np.isfinite(d[cols_pat].apply(pd.to_numeric, errors="coerce")).all(axis=1)
            frac = completo.groupby(d["subject_id"]).mean()
            t["ppg_completo"] = np.where(frac.reindex(t.index) >= 1.0, "=1", "<1")
        por_conj[nombre] = t
    bins = cortes_terciles(medianas_sqi["dev"]) if "dev" in medianas_sqi else None
    if bins is not None:
        info["cortes_calidad_dev"] = [None if not np.isfinite(b) else float(b) for b in bins]
        for nombre, med in medianas_sqi.items():
            por_conj[nombre]["calidad_senal"] = aplicar_terciles(med, bins).reindex(por_conj[nombre].index)
    else:
        info["calidad_senal"] = "pendiente: sin sqi_composite suficiente en dev"
    return por_conj, info


def tabla_estratos(df: pd.DataFrame, q: float | None, tecnicas: pd.DataFrame | None) -> pd.DataFrame:
    p = tabla_pacientes(df, q)
    if tecnicas is not None and not tecnicas.empty:
        p = p.join(tecnicas, how="left")
    for a, b in CRUCES:
        if a in p.columns and b in p.columns:
            p[f"{a}×{b}"] = p[a].astype(str) + " | " + p[b].astype(str)
    return p


def variables_disponibles(p: pd.DataFrame) -> list[str]:
    cruces = [f"{a}×{b}" for a, b in CRUCES]
    return [v for v in (*VARIABLES_DEMOGRAFICAS, *VARIABLES_TECNICAS, *cruces) if v in p.columns]


def _auc_seguro(y_bin: np.ndarray, score: np.ndarray, min_pos: int) -> tuple[float | None, str | None]:
    from sklearn.metrics import roc_auc_score

    pos = int(np.sum(y_bin))
    neg = int(len(y_bin) - pos)
    if pos < min_pos or neg < min_pos:
        return None, f"menos de {min_pos} pacientes por clase ({pos}/{neg})"
    return float(roc_auc_score(y_bin, score)), None


def metricas_estrato(
    d_sub: pd.DataFrame,
    q: float | None,
    corte: float | None,
    cfg: ConfigFase5,
    con_ic: bool,
    semilla: int,
) -> dict[str, Any]:
    m = metricas_por_paciente(d_sub)
    out: dict[str, Any] = {
        "mae": m["mae_paciente"],
        "sesgo": m["me_sesgo"],
        "de_error": m["sd_error"],
        "pct_10": m["pct_10"],
    }
    if q is not None:
        out["cobertura"] = cobertura(d_sub, q)["cobertura_paciente"]
    ag = agregar_por_paciente(d_sub)
    y_bin = (ag["y"] >= UMBRAL_HTA).astype(int).to_numpy()
    out["auc_hta_140"], motivo_auc = _auc_seguro(y_bin, ag["pred"].to_numpy(), cfg.min_positivos)
    if motivo_auc:
        out["auc_motivo"] = motivo_auc
    if corte is not None:
        mc = matriz_confusion(ag["y"] >= UMBRAL_HTA, ag["pred"] >= corte)
        op = metricas_operativas(mc)
        pos, neg = mc["vp"] + mc["fn"], mc["vn"] + mc["fp"]
        out["n_hta"] = int(pos)
        out["sensibilidad"] = op["sensibilidad"] if pos >= cfg.min_positivos else None
        out["especificidad"] = op["especificidad"] if neg >= cfg.min_positivos else None
    if con_ic and cfg.n_bootstrap > 0:

        def _f(d: pd.DataFrame) -> dict[str, float]:
            r = {"mae": float(metricas_por_paciente(d)["mae_paciente"])}
            if corte is not None:
                a = agregar_por_paciente(d)
                pos = a["y"] >= UMBRAL_HTA
                r["sensibilidad"] = (
                    float(((a["pred"] >= corte) & pos).sum() / pos.sum())
                    if pos.sum() >= cfg.min_positivos
                    else float("nan")
                )
            return r

        ic = ic_a_dict(bootstrap_por_paciente(d_sub, _f, n=cfg.n_bootstrap, semilla=semilla, alfa=cfg.alfa_ic))
        out["mae_ic"] = ic["mae"]
        if "sensibilidad" in ic and out.get("sensibilidad") is not None:
            out["sensibilidad_ic"] = ic["sensibilidad"]
    return out


def holm(pvals: dict[str, float]) -> dict[str, float]:
    orden = sorted(pvals, key=pvals.get)
    m = len(orden)
    ajust: dict[str, float] = {}
    acum = 0.0
    for i, k in enumerate(orden):
        acum = max(acum, min(1.0, (m - i) * pvals[k]))
        ajust[k] = acum
    return ajust


def heterogeneidad(
    p: pd.DataFrame,
    var: str,
    estratos_ok: list[str],
    n_boot: int,
    semilla: int,
    dif_clinica: float = 2.0,
) -> dict[str, Any]:
    rng = np.random.default_rng(semilla)
    res: dict[str, Any] = {}
    pvals: dict[str, float] = {}
    validos = p[p[var].notna() & (p[var].astype(str) != "nan")]
    etiquetas = validos[var].astype(str)
    for e in estratos_ok:
        a = validos.loc[etiquetas == e, "mae"].to_numpy(float)
        b = validos.loc[etiquetas != e, "mae"].to_numpy(float)
        if a.size < 2 or b.size < 2:
            continue
        dif = float(a.mean() - b.mean())
        boot = np.array(
            [rng.choice(a, a.size).mean() - rng.choice(b, b.size).mean() for _ in range(max(n_boot, 1))]
        )
        pv = float(min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))))
        pvals[e] = pv
        res[e] = {
            "mae_estrato": float(a.mean()),
            "mae_resto": float(b.mean()),
            "dif_vs_resto": dif,
            "dif_ic": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p": pv,
        }
    for e, pa in holm(pvals).items():
        res[e]["p_holm"] = pa
        res[e]["peor_que_resto"] = bool(pa < 0.05 and res[e]["dif_vs_resto"] > dif_clinica)
    return res


def evaluar_conjunto(
    df: pd.DataFrame,
    tecnicas: pd.DataFrame | None,
    parametros: dict[str, Any],
    cfg: ConfigFase5,
    semilla: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    q = parametros.get("q_90")
    corte = ((parametros.get("cortes") or {}).get(str(int(UMBRAL_HTA))) or {}).get(
        parametros.get("criterio_operativo", "sens_090")
    )
    p = tabla_estratos(df, q, tecnicas)
    out: dict[str, Any] = {"mae_global": float(p["mae"].mean()), "n_pacientes": len(p)}
    for k, var in enumerate(variables_disponibles(p)):
        estratos: dict[str, Any] = {}
        ok: list[str] = []
        for e, sub in p.groupby(var, dropna=True):
            n = len(sub)
            estado = estado_estrato(n, cfg)
            d_sub = df[df["subject_id"].isin(sub.index)]
            fila: dict[str, Any] = {"n_pacientes": int(n), "n_ventanas": len(d_sub), "estado": estado}
            if estado != "suprimido":
                fila.update(metricas_estrato(d_sub, q, corte, cfg, con_ic=estado == "ok", semilla=semilla + k))
            if estado == "ok":
                ok.append(str(e))
            estratos[str(e)] = fila
        out[var] = {
            "estratos": estratos,
            "heterogeneidad": heterogeneidad(
                p.assign(**{var: p[var].astype(str)}), var, ok, cfg.n_bootstrap, semilla + 100 + k, cfg.dif_clinica_mmhg
            ),
        }
    return out, p


def estratos_problema(conjuntos_res: dict[str, Any]) -> list[dict[str, Any]]:
    filas = []
    for conj, res in conjuntos_res.items():
        if not isinstance(res, dict):
            continue
        for var, v in res.items():
            if not isinstance(v, dict) or "heterogeneidad" not in v:
                continue
            for e, h in v["heterogeneidad"].items():
                if h.get("peor_que_resto"):
                    filas.append(
                        {
                            "conjunto": conj,
                            "variable": var,
                            "estrato": e,
                            "mae": h["mae_estrato"],
                            "dif_vs_resto": h["dif_vs_resto"],
                            "p_holm": h["p_holm"],
                        }
                    )
    return filas


def consistencia_dev_test(dev: dict[str, Any], test: dict[str, Any]) -> list[dict[str, Any]]:
    filas = []
    for var, v in dev.items():
        if not isinstance(v, dict) or "estratos" not in v or var not in test:
            continue
        for e, f in v["estratos"].items():
            g = test[var]["estratos"].get(e)
            if f.get("estado") == "ok" and g and g.get("estado") == "ok":
                filas.append(
                    {
                        "variable": var,
                        "estrato": e,
                        "mae_dev": f["mae"],
                        "mae_test": g["mae"],
                        "empeora_en_test_mmhg": g["mae"] - f["mae"],
                    }
                )
    return filas


def figura_forest(res: dict[str, Any], ruta, titulo: str):
    plt = plt_sin_pantalla()
    etiquetas, est, li, ls = [], [], [], []
    for var, v in res.items():
        if not isinstance(v, dict) or "estratos" not in v:
            continue
        for e, f in v["estratos"].items():
            if f.get("estado") != "ok":
                continue
            ic = f.get("mae_ic") or {}
            etiquetas.append(f"{var}: {e}")
            est.append(f["mae"])
            li.append(ic.get("li", f["mae"]))
            ls.append(ic.get("ls", f["mae"]))
    if not est:
        return None
    y = np.arange(len(est))[::-1]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.28 * len(est))))
    est_a = np.asarray(est, float)
    li_a = np.asarray(li, float)
    ls_a = np.asarray(ls, float)
    li_a = np.where(np.isnan(li_a), est_a, li_a)
    ls_a = np.where(np.isnan(ls_a), est_a, ls_a)
    ax.errorbar(est_a, y, xerr=[est_a - li_a, ls_a - est_a], fmt="o", ms=4)
    ax.axvline(res["mae_global"], color="C3", ls="--", label=f"MAE global {res['mae_global']:.1f}")
    ax.set_yticks(y, etiquetas, fontsize=7)
    ax.set_xlabel("MAE por paciente (mmHg) con IC 95 %")
    ax.set_title(titulo)
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def figura_dev_vs_test(filas: list[dict[str, Any]], ruta):
    if not filas:
        return None
    plt = plt_sin_pantalla()
    t = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(t["mae_dev"], t["mae_test"], s=18)
    lo, hi = float(min(t["mae_dev"].min(), t["mae_test"].min())), float(max(t["mae_dev"].max(), t["mae_test"].max()))
    ax.plot([lo, hi], [lo, hi], "k:", label="Igual en dev y test")
    for _, f in t.nlargest(5, "empeora_en_test_mmhg").iterrows():
        ax.annotate(f"{f['variable']}: {f['estrato']}", (f["mae_dev"], f["mae_test"]), fontsize=6)
    ax.set_xlabel("MAE por paciente en dev (OOF)")
    ax.set_ylabel("MAE por paciente en test")
    ax.set_title("Estratos: dev vs test congelado")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def ejecutar(cfg: ConfigFase5, con_tecnicas: bool = True) -> dict[str, Any]:
    cfg.preparar()
    escalon, origen, conjuntos = cargar_conjuntos(cfg)
    parametros = cargar_parametros_congelados(cfg)
    tecnicas, info_tec = variables_tecnicas(conjuntos, cfg) if con_tecnicas else ({}, {"estado": "omitidas"})
    resultados: dict[str, Any] = {}
    figs = []
    for k, (nombre, df) in enumerate(conjuntos.items()):
        if df is None:
            resultados[nombre] = "pendiente: corra --fase 3 --pasos cierre"
            continue
        res, _ = evaluar_conjunto(df, tecnicas.get(nombre), parametros, cfg, cfg.semilla + 1000 * k)
        for v in VARIABLES_TECNICAS:
            if v not in res:
                res[v] = info_tec.get(v) if isinstance(info_tec.get(v), str) else (
                    info_tec["estado"] if info_tec["estado"] != "ok" else "pendiente: variable no disponible"
                )
        resultados[nombre] = res
        figs.append(figura_forest(res, cfg.figura_dir / f"forest_mae_{nombre}.png", f"MAE por estrato · {nombre}"))
    consist = (
        consistencia_dev_test(resultados["dev"], resultados["test"])
        if isinstance(resultados.get("test"), dict)
        else []
    )
    figs.append(figura_dev_vs_test(consist, cfg.figura_dir / "dev_vs_test_estratos.png"))
    return {
        "escalon": escalon,
        "origen_seleccion": origen,
        "parametros_congelados": parametros,
        "variables_tecnicas": info_tec,
        "conjuntos": resultados,
        "estratos_problema": estratos_problema(resultados),
        "consistencia_dev_test": consist,
        "figuras": [f.name for f in figs if f],
    }


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso
    from src.fase5.tablas_latex_f5 import tabla_estratificacion

    p = argparse.ArgumentParser(description="Fase 5 - Paso 1: evaluación estratificada")
    p.add_argument("--n-bootstrap", type=int, default=None)
    args = p.parse_args(argv)
    cfg = ConfigFase5() if args.n_bootstrap is None else ConfigFase5(n_bootstrap=args.n_bootstrap)
    if not cfg.resumen_fase4.exists():
        print("ERROR: corra antes --fase 4 (falta resumen_fase4.json)")
        return ERROR
    try:
        res = ejecutar(cfg)
    except EntradaFaltanteError as exc:
        print(f"ERROR: {exc}")
        return ERROR
    ruta = escribir_json_atomico(cfg.out_dir / "estratificacion.json", res)
    tabla = tabla_estratificacion(cfg)
    registrar_paso(
        cfg.fase4,
        "estratificacion",
        {"n_estratos_problema": len(res["estratos_problema"])},
        {"n_bootstrap": cfg.n_bootstrap, "min_pacientes": cfg.min_pacientes_estrato},
        [ruta, tabla, *[cfg.figura_dir / f for f in res["figuras"]]],
        fase=5,
    )
    print(f"[estratificacion] {ruta} · estratos problema: {len(res['estratos_problema'])}")
    return OK


if __name__ == "__main__":
    sys.exit(main())
