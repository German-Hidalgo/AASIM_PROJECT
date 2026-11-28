from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.config_fase4 import (
    ConfigFase4,
    EntradaFaltanteError,
    cargar_dummy_oof,
    cargar_json,
    cargar_oof,
    cargar_test,
    escalon_seleccionado,
    guardar_figura,
    guardar_json,
    leer_escalera,
    plt_sin_pantalla,
)
from src.evaluation.estadistica import (
    bootstrap_por_paciente,
    ic_a_dict,
    metricas_por_paciente,
    metricas_regresion,
)

AAMI_ME_MAX: float = 5.0
AAMI_SD_MAX: float = 8.0
BHS_GRADOS: dict[str, tuple[float, float, float]] = {
    "A": (60, 85, 95),
    "B": (50, 75, 90),
    "C": (40, 65, 85),
}
COBERTURA_ACEPTABLE: tuple[float, float] = (0.85, 0.95)
ANCHO_UTIL_MAX_MMHG: float = 30.0
CV_MAX: float = 0.15
LIMITACION_ESTABILIDAD = (
    "PulseDB tiene segmentos de 10 s y ~20 ventanas por paciente dentro de un mismo "
    "registro: la estabilidad medida es de minutos u horas, no de días o semanas."
)


def grado_bhs(p5: float, p10: float, p15: float) -> str:
    for g, (a, b, c) in BHS_GRADOS.items():
        if p5 * 100 >= a and p10 * 100 >= b and p15 * 100 >= c:
            return g
    return "D"


def cumple_aami(me: float, sd: float) -> bool:
    return bool(abs(me) <= AAMI_ME_MAX and sd <= AAMI_SD_MAX)


def _metricas_ventana(df: pd.DataFrame) -> dict[str, float]:
    return metricas_regresion(df["y_true"].to_numpy(), df["y_pred"].to_numpy())


def desempeno(
    df: pd.DataFrame,
    dummy: pd.DataFrame | None,
    n_boot: int,
    semilla: int,
    alfa_ic: float = 0.05,
) -> dict[str, Any]:
    por_paciente = bootstrap_por_paciente(
        df, metricas_por_paciente, n=n_boot, semilla=semilla, alfa=alfa_ic
    )
    por_ventana = bootstrap_por_paciente(
        df, _metricas_ventana, n=n_boot, semilla=semilla + 1, alfa=alfa_ic
    )
    mv = {k: v[0] for k, v in por_ventana.items()}
    out: dict[str, Any] = {
        "por_paciente": ic_a_dict(por_paciente),
        "por_ventana": ic_a_dict(por_ventana),
        "aami_marco": {
            "me": mv["me_sesgo"],
            "sd": mv["sd_error"],
            "cumple": cumple_aami(mv["me_sesgo"], mv["sd_error"]),
            "nota": "Norma de dispositivos de manguito: solo marco de comparación.",
        },
        "bhs_marco": {
            "pct_5": mv["pct_5"],
            "pct_10": mv["pct_10"],
            "pct_15": mv["pct_15"],
            "grado": grado_bhs(mv["pct_5"], mv["pct_10"], mv["pct_15"]),
        },
    }
    if dummy is not None and not dummy.empty:
        md = metricas_por_paciente(dummy)
        mp = por_paciente["mae_paciente"][0]
        out["dummy"] = {"mae_paciente": md["mae_paciente"], "mae": md["mae"]}
        out["cociente_mae_vs_dummy"] = (
            float(mp / md["mae_paciente"]) if md["mae_paciente"] > 0 else None
        )
    return out


def cuantil_conformal(
    res_abs: np.ndarray, sujetos: np.ndarray, alfa: float = 0.10
) -> float:
    res_abs = np.asarray(res_abs, dtype=float)
    s = pd.Series(np.asarray(sujetos).astype(str))
    w = 1.0 / s.map(s.value_counts()).to_numpy(dtype=float)
    orden = np.argsort(res_abs, kind="stable")
    cw = np.cumsum(w[orden]) / w.sum()
    nivel = min(1.0, (1 - alfa) * (1 + 1 / len(np.unique(s))))
    i = min(int(np.searchsorted(cw, nivel)), len(res_abs) - 1)
    return float(res_abs[orden][i])


def cuantil_conformal_paciente(
    res_abs: np.ndarray, sujetos: np.ndarray, alfa: float = 0.10
) -> float:
    mx = pd.Series(np.asarray(res_abs, dtype=float)).groupby(
        np.asarray(sujetos).astype(str)
    ).max().to_numpy()
    n = mx.size
    k = min(n - 1, int(np.ceil((n + 1) * (1 - alfa))) - 1)
    return float(np.sort(mx)[max(k, 0)])


def parametros_incertidumbre(oof_sel: pd.DataFrame, alfa: float = 0.10) -> dict[str, Any]:
    res = (oof_sel["y_pred"] - oof_sel["y_true"]).to_numpy(dtype=float)
    suj = oof_sel["subject_id"].astype(str).to_numpy()
    return {
        "sigma_residuos": float(np.std(res, ddof=1)),
        "q_90": cuantil_conformal(np.abs(res), suj, alfa),
        "q_90_por_paciente_max": cuantil_conformal_paciente(np.abs(res), suj, alfa),
        "modo_conformal": "ponderado_por_ventana",
        "alfa": alfa,
        "n_pacientes_calibracion": int(len(np.unique(suj))),
        "n_ventanas_calibracion": len(res),
    }


def cobertura(df: pd.DataFrame, q: float) -> dict[str, float]:
    dentro = (df["y_pred"] - df["y_true"]).abs() <= q
    por_pac = dentro.groupby(df["subject_id"]).mean()
    return {
        "cobertura_ventana": float(dentro.mean()) if len(dentro) else float("nan"),
        "cobertura_paciente": float(por_pac.mean()) if len(por_pac) else float("nan"),
        "frac_pacientes_todo_cubierto": float((por_pac == 1).mean()) if len(por_pac) else float("nan"),
    }


def _estrato_pas(y_pac: pd.Series) -> pd.Series:
    return pd.cut(
        y_pac, bins=[-np.inf, 120, 140, np.inf], labels=["<120", "120-140", ">=140"], right=False
    ).astype(str)


def cobertura_subgrupos(df: pd.DataFrame, q: float, min_pac: int) -> dict[str, Any]:
    d = df.copy()
    pac_y = d.groupby("subject_id")["y_true"].median()
    d["estrato_pas"] = d["subject_id"].map(_estrato_pas(pac_y))
    out: dict[str, Any] = {}
    for col in ("source", "biological_sex", "estrato_pas"):
        if col not in d.columns or d[col].isna().all():
            continue
        out[col] = {}
        for g, sub in d.groupby(col):
            n_pac = sub["subject_id"].nunique()
            c = cobertura(sub, q)
            c["n_pacientes"] = int(n_pac)
            c["suficiente"] = bool(n_pac >= min_pac)
            out[col][str(g)] = c
    return out


def estabilidad_temporal(df: pd.DataFrame, min_ventanas: int = 5) -> dict[str, Any]:
    from scipy.stats import spearmanr

    d = df.sort_values(["subject_id", "win_index"]).copy()
    d["residuo"] = d["y_pred"] - d["y_true"]
    rhos, pvals = [], []
    for _, g in d.groupby("subject_id"):
        if len(g) < min_ventanas or g["win_index"].nunique() < 3 or g["residuo"].nunique() < 2:
            continue
        r = spearmanr(g["win_index"], g["residuo"])
        if np.isfinite(r.statistic):
            rhos.append(float(r.statistic))
            pvals.append(float(r.pvalue))
    rhos_a, pvals_a = np.asarray(rhos), np.asarray(pvals)
    rango = d.groupby("subject_id")["win_index"].rank(method="first", pct=True)
    d["tercil"] = pd.cut(rango, [0, 1 / 3, 2 / 3, 1.0], labels=["inicio", "medio", "final"])
    mae_tercil = {
        str(t): float(g["residuo"].abs().groupby(g["subject_id"]).mean().mean())
        for t, g in d.groupby("tercil", observed=True)
    }
    return {
        "n_pacientes_evaluados": len(rhos),
        "rho_mediana": float(np.median(rhos_a)) if rhos else None,
        "rho_p25": float(np.percentile(rhos_a, 25)) if rhos else None,
        "rho_p75": float(np.percentile(rhos_a, 75)) if rhos else None,
        "pct_pacientes_deriva": (
            float(np.mean((np.abs(rhos_a) > 0.5) & (pvals_a < 0.05))) if rhos else None
        ),
        "mae_paciente_por_tercil": mae_tercil,
        "rhos": rhos,
    }


def estabilidad_pliegues_semillas(cfg: ConfigFase4, escalon: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fila = next(
        (r for r in leer_escalera(cfg).get("escalera", []) if r.get("id") == escalon), None
    )
    if fila and fila.get("mae_val_paciente_por_pliegue"):
        m = np.asarray(fila["mae_val_paciente_por_pliegue"], dtype=float)
        cv = float(m.std(ddof=1) / m.mean()) if m.size > 1 and m.mean() > 0 else None
        out["entre_pliegues"] = {
            "media": float(m.mean()),
            "de": float(m.std(ddof=1)) if m.size > 1 else None,
            "cv": cv,
            "acepta": bool(cv is not None and cv < CV_MAX),
        }
    rep = cargar_json(cfg.out_dir / "reporte_experimentos.json") or {}
    sem = (rep.get("reproducibilidad") or {}).get("sensibilidad_semilla")
    if sem and sem.get("media"):
        cv = float(sem["de"] / sem["media"]) if sem.get("de") is not None else None
        out["entre_semillas"] = {
            "media": sem["media"],
            "de": sem.get("de"),
            "cv": cv,
            "acepta": bool(cv is not None and cv < CV_MAX),
        }
    else:
        out["entre_semillas"] = "pendiente: corra antes --fase 4 --pasos reporte_exp"
    return out


def decaimiento_calibrado(cfg: ConfigFase4) -> dict[str, Any] | None:
    res = cargar_json(cfg.calibrado)
    if not res or not res.get("error_por_distancia"):
        return None
    tabla = pd.DataFrame(res["error_por_distancia"])
    return {
        "k_ventanas_calibracion": res.get("k_ventanas_calibracion"),
        "tabla": tabla.to_dict(orient="records"),
    }


def ventanas_con_nan(cfg: ConfigFase4, escalon: str) -> dict[str, Any] | str:
    from src.evaluation.config_fase4 import cargar_abt_fase4
    from src.modeling.escalera_modelos import columnas_escalon

    if escalon == "5_red_hibrida":
        return "no aplica: la red híbrida no usa la ABT"
    try:
        abt = cargar_abt_fase4(cfg)
    except (FileNotFoundError, ValueError) as exc:
        return f"pendiente: {exc}"
    dev = abt[abt["split"].isin(["train", "val"])]
    cols = columnas_escalon(escalon, dev.columns)
    if dev.empty or not cols:
        return "sin datos"
    num = dev[cols].apply(pd.to_numeric, errors="coerce")
    alguna = num.isna().any(axis=1)
    return {
        "pct_ventanas_con_nan": float(alguna.mean()),
        "pct_pacientes_con_alguna": float(alguna.groupby(dev["subject_id"]).any().mean()),
        "nan_por_feature": {c: float(v) for c, v in num.isna().mean().items() if v > 0},
        "nota": "En inferencia estas ventanas salen rechazadas (valor_no_finito).",
    }


def figura_cobertura(cob_sub: dict[str, Any], q: float, ruta, titulo: str):
    plt = plt_sin_pantalla()
    etiquetas, valores = [], []
    for col, grupos in cob_sub.items():
        for g, c in grupos.items():
            etiquetas.append(f"{col}={g}\n(n={c['n_pacientes']})")
            valores.append(c["cobertura_ventana"])
    if not valores:
        return None
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(valores)), 4))
    ax.bar(range(len(valores)), valores, color="#4C72B0")
    ax.axhspan(*COBERTURA_ACEPTABLE, color="green", alpha=0.12, label="aceptable 0.85-0.95")
    ax.axhline(0.90, ls="--", color="gray", lw=1)
    ax.set_xticks(range(len(valores)), etiquetas, fontsize=7)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Cobertura (ventanas)")
    ax.set_title(f"{titulo} · intervalo ± {q:.1f} mmHg")
    ax.legend(fontsize=7)
    return guardar_figura(fig, ruta)


def figura_estabilidad(est: dict[str, Any], ruta):
    plt = plt_sin_pantalla()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    if est["rhos"]:
        a1.hist(est["rhos"], bins=20, color="#55A868")
        a1.axvline(0, color="k", lw=1)
    a1.set_xlabel("Spearman residuo vs win_index (por paciente)")
    a1.set_ylabel("Pacientes")
    t = est["mae_paciente_por_tercil"]
    a2.bar(list(t), list(t.values()), color="#C44E52")
    a2.set_ylabel("MAE por paciente (mmHg)")
    a2.set_title("Tercil temporal del registro")
    return guardar_figura(fig, ruta)


MIN_VENTANAS_DISTANCIA = 10
SERIES_DECAIMIENTO = (
    ("mae_lightgbm_calibrado_con_pat", "o-", "LightGBM calibrado (con PAT)"),
    ("mae_ridge_calibrado_con_pat", "^-", "Ridge calibrado (con PAT)"),
    ("mae_solo_calibracion", "s--", "Solo calibración"),
    ("mae_ridge", "o-", "Ridge calibrado"),
    ("mae_dummy", "s--", "Dummy calibrado"),
)


def figura_decaimiento(dec: dict[str, Any], ruta):
    plt = plt_sin_pantalla()
    t = pd.DataFrame(dec["tabla"])
    if "n_ventanas" in t.columns:
        t = t[t["n_ventanas"] >= MIN_VENTANAS_DISTANCIA]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    dibujadas = 0
    for columna, estilo, etiqueta in SERIES_DECAIMIENTO:
        if columna in t.columns:
            ax.plot(t["distancia"], t[columna], estilo, label=etiqueta)
            dibujadas += 1
    if dibujadas == 0:
        plt.close(fig)
        raise KeyError(f"Columnas de decaimiento no reconocidas: {list(t.columns)}")
    ax.set_xlabel("Ventanas desde la calibración")
    ax.set_ylabel("MAE PAS (mmHg)")
    ax.set_title("Decaimiento de la calibración")
    ax.legend()
    return guardar_figura(fig, ruta)


def ejecutar(cfg: ConfigFase4) -> dict[str, Any]:
    cfg.preparar()
    oof = cargar_oof(cfg)
    escalon, origen = escalon_seleccionado(cfg, oof, con_origen=True)
    oof_sel = oof[oof["escalon"] == escalon].reset_index(drop=True)
    dummy = cargar_dummy_oof(cfg)
    test = cargar_test(cfg)

    inc = parametros_incertidumbre(oof_sel, cfg.alfa)
    q = inc["q_90"]
    figuras = []
    out: dict[str, Any] = {
        "escalon": escalon,
        "origen_seleccion": origen,
        "desempeno": {
            "dev_oof": desempeno(oof_sel, dummy, cfg.n_bootstrap, cfg.semilla, cfg.alfa_ic)
        },
        "parametros_inferencia": inc,
        "incertidumbre": {
            "dev_oof": {**cobertura(oof_sel, q), "nota": "in-sample para la calibración"},
            "ancho_intervalo_mmhg": 2 * q,
            "utilidad_clinica": (
                "sin utilidad clínica (ancho > 30 mmHg)" if 2 * q > ANCHO_UTIL_MAX_MMHG else "ancho aceptable"
            ),
        },
    }
    cob_dev = cobertura_subgrupos(oof_sel, q, cfg.min_pacientes_subgrupo)
    out["incertidumbre"]["subgrupos_dev"] = cob_dev
    f = figura_cobertura(cob_dev, q, cfg.figura_dir / "cobertura_dev.png", "Cobertura OOF")
    figuras += [f] if f else []

    if test is not None and not test.empty:
        out["desempeno"]["test"] = desempeno(test, None, cfg.n_bootstrap, cfg.semilla, cfg.alfa_ic)
        ct = cobertura(test, q)
        ct["acepta"] = bool(COBERTURA_ACEPTABLE[0] <= ct["cobertura_ventana"] <= COBERTURA_ACEPTABLE[1])
        out["incertidumbre"]["test"] = ct
        cob_t = cobertura_subgrupos(test, q, cfg.min_pacientes_subgrupo)
        out["incertidumbre"]["subgrupos_test"] = cob_t
        f = figura_cobertura(cob_t, q, cfg.figura_dir / "cobertura_test.png", "Cobertura test congelado")
        figuras += [f] if f else []
        mae_dummy = (cargar_json(cfg.test_final) or {}).get("metricas_dummy_test", {}).get("mae_por_paciente")
        if mae_dummy:
            mp = out["desempeno"]["test"]["por_paciente"]["mae_paciente"]["est"]
            out["desempeno"]["test"]["cociente_mae_vs_dummy"] = float(mp / mae_dummy)
    else:
        out["desempeno"]["test"] = "pendiente: corra --fase 3 --pasos cierre"
        out["incertidumbre"]["test"] = "pendiente: corra --fase 3 --pasos cierre"

    out["ventanas_con_nan_dev"] = ventanas_con_nan(cfg, escalon)
    est = estabilidad_temporal(oof_sel)
    figuras.append(figura_estabilidad(est, cfg.figura_dir / "estabilidad_temporal_dev.png"))
    est_out = {k: v for k, v in est.items() if k != "rhos"}
    out["estabilidad"] = {
        "temporal_dev": est_out,
        "pliegues_semillas": estabilidad_pliegues_semillas(cfg, escalon),
        "limitacion": LIMITACION_ESTABILIDAD,
    }
    dec = decaimiento_calibrado(cfg)
    if dec:
        out["estabilidad"]["modo_calibrado"] = dec
        figuras.append(figura_decaimiento(dec, cfg.figura_dir / "calibracion_decaimiento.png"))
    else:
        out["estabilidad"]["modo_calibrado"] = "pendiente: corra --fase 3 --pasos calibrado"
    out["figuras"] = [str(f.name) for f in figuras if f]
    return out


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso, sha256_archivo
    from src.evaluation.tablas_latex import tabla_desempeno

    p = argparse.ArgumentParser(description="Fase 4 - Paso 5: validez técnica")
    p.add_argument("--n-bootstrap", type=int, default=None)
    args = p.parse_args(argv)
    cfg = ConfigFase4() if args.n_bootstrap is None else ConfigFase4(n_bootstrap=args.n_bootstrap)
    try:
        res = ejecutar(cfg)
    except EntradaFaltanteError as exc:
        print(f"ERROR: {exc}")
        return 1
    ruta = guardar_json(cfg.out_dir / "validez_tecnica.json", res)
    tabla = tabla_desempeno(cfg)
    registrar_paso(
        cfg,
        "validez_tec",
        {"q_90": res["parametros_inferencia"]["q_90"], "sigma": res["parametros_inferencia"]["sigma_residuos"]},
        {"alfa": cfg.alfa, "n_bootstrap": cfg.n_bootstrap, "escalon": res["escalon"]},
        [ruta, tabla, *[cfg.figura_dir / f for f in res["figuras"]]],
        hash_datos=sha256_archivo(cfg.oof),
    )
    print(f"[validez_tec] {ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
