from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.config_fase4 import (
    ConfigFase4,
    EntradaFaltanteError,
    cargar_abt_fase4,
    cargar_oof,
    cargar_test,
    escalon_seleccionado,
    guardar_figura,
    guardar_json,
    plt_sin_pantalla,
)
from src.evaluation.estadistica import agregar_por_paciente, bootstrap_por_paciente, ic_a_dict

COSTOS_DEFAULT: dict[str, Any] = {
    "caso_uso": "tamizaje de HTA en monitoreo continuo; positivo -> confirmación con manguito",
    "costo_falso_negativo": 5.0,
    "costo_falso_positivo": 1.0,
    "costo_confirmacion_manguito_usd": 2.0,
    "costo_evento_no_detectado_usd": 50.0,
}
CRITERIO_OPERATIVO = "sens_090"
PTS_DECISION = np.round(np.arange(0.05, 0.601, 0.01), 2)
COCIENTES_COSTO = (2, 5, 10, 20)


def leer_costos(ruta: Path) -> dict[str, Any]:
    ruta = Path(ruta)
    if not ruta.exists():
        return dict(COSTOS_DEFAULT)
    return {**COSTOS_DEFAULT, **json.loads(ruta.read_text(encoding="utf-8"))}


def elegir_cortes(
    y_bin: np.ndarray, score: np.ndarray, c_fn: float, c_fp: float
) -> dict[str, float]:
    from sklearn.metrics import roc_curve

    y_bin = np.asarray(y_bin, dtype=int)
    score = np.asarray(score, dtype=float)
    fpr, tpr, thr = roc_curve(y_bin, score)
    thr = np.where(np.isfinite(thr), thr, score.max() + 1e-6)
    P = int(y_bin.sum())
    N = len(y_bin) - P
    youden = thr[int(np.argmax(tpr - fpr))]
    sens90 = thr[int(np.argmax(tpr >= 0.90))]
    costo = c_fn * (1 - tpr) * P + c_fp * fpr * N
    return {
        "youden": float(youden),
        "sens_090": float(sens90),
        "costo_min": float(thr[int(np.argmin(costo))]),
    }


def cortes_por_umbral(
    oof_sel: pd.DataFrame,
    umbrales: tuple[float, ...],
    costos: dict[str, Any],
    nivel: str = "paciente",
) -> dict[str, dict[str, float]]:
    if nivel == "paciente":
        ag = agregar_por_paciente(oof_sel)
        y_all, s_all = ag["y"].to_numpy(), ag["pred"].to_numpy()
    else:
        y_all, s_all = oof_sel["y_true"].to_numpy(), oof_sel["y_pred"].to_numpy()
    out: dict[str, dict[str, float]] = {}
    for u in umbrales:
        y_bin = (y_all >= u).astype(int)
        if y_bin.min() == y_bin.max():
            continue
        out[str(int(u))] = elegir_cortes(
            y_bin, s_all, costos["costo_falso_negativo"], costos["costo_falso_positivo"]
        )
    return out


def matriz_confusion(y_bin: np.ndarray, pos: np.ndarray) -> dict[str, int]:
    y_bin, pos = np.asarray(y_bin, bool), np.asarray(pos, bool)
    return {
        "vp": int((pos & y_bin).sum()),
        "fp": int((pos & ~y_bin).sum()),
        "fn": int((~pos & y_bin).sum()),
        "vn": int((~pos & ~y_bin).sum()),
    }


def metricas_operativas(mc: dict[str, int]) -> dict[str, float]:
    def _div(a: float, b: float) -> float:
        return float(a / b) if b > 0 else float("nan")

    return {
        "sensibilidad": _div(mc["vp"], mc["vp"] + mc["fn"]),
        "especificidad": _div(mc["vn"], mc["vn"] + mc["fp"]),
        "vpp": _div(mc["vp"], mc["vp"] + mc["fp"]),
        "vpn": _div(mc["vn"], mc["vn"] + mc["fn"]),
    }


def evaluar_corte(
    df: pd.DataFrame, umbral: float, corte: float, n_boot: int, semilla: int
) -> dict[str, Any]:

    def _pac(d: pd.DataFrame) -> dict[str, float]:
        ag = agregar_por_paciente(d)
        return metricas_operativas(matriz_confusion(ag["y"] >= umbral, ag["pred"] >= corte))

    def _ven(d: pd.DataFrame) -> dict[str, float]:
        return metricas_operativas(matriz_confusion(d["y_true"] >= umbral, d["y_pred"] >= corte))

    ag = agregar_por_paciente(df)
    return {
        "corte_mmhg": corte,
        "matriz_paciente": matriz_confusion(ag["y"] >= umbral, ag["pred"] >= corte),
        "matriz_ventana": matriz_confusion(df["y_true"] >= umbral, df["y_pred"] >= corte),
        "por_paciente": ic_a_dict(bootstrap_por_paciente(df, _pac, n=n_boot, semilla=semilla)),
        "por_ventana": ic_a_dict(bootstrap_por_paciente(df, _ven, n=n_boot, semilla=semilla + 1)),
    }


def prob_hta(pred: np.ndarray, umbral: float, sigma: float) -> np.ndarray:
    from scipy.stats import norm

    return 1.0 - norm.cdf((umbral - np.asarray(pred, dtype=float)) / sigma)


def beneficio_neto(y: np.ndarray, prob: np.ndarray, pts: np.ndarray) -> list[float]:
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    n = len(y)
    return [
        float(((prob >= pt) & (y == 1)).sum() / n - ((prob >= pt) & (y == 0)).sum() / n * pt / (1 - pt))
        for pt in pts
    ]


def beneficio_todos(prev: float, pts: np.ndarray) -> list[float]:
    return [float(prev - (1 - prev) * pt / (1 - pt)) for pt in pts]


def curva_decision(df: pd.DataFrame, umbral: float, sigma: float) -> dict[str, Any]:
    ag = agregar_por_paciente(df)
    y = (ag["y"] >= umbral).astype(int).to_numpy()
    prob = prob_hta(ag["pred"].to_numpy(), umbral, sigma)
    prev = float(y.mean())
    return {
        "pts": PTS_DECISION.tolist(),
        "modelo": beneficio_neto(y, prob, PTS_DECISION),
        "todos": beneficio_todos(prev, PTS_DECISION),
        "ninguno": [0.0] * len(PTS_DECISION),
        "prevalencia": prev,
    }


def cohorte_1000(df: pd.DataFrame, umbral: float, corte: float) -> dict[str, float]:
    ag = agregar_por_paciente(df)
    mc = matriz_confusion(ag["y"] >= umbral, ag["pred"] >= corte)
    n = sum(mc.values())
    escala = 1000.0 / n if n else float("nan")
    vp, fp, fn = mc["vp"] * escala, mc["fp"] * escala, mc["fn"] * escala
    return {
        "vp": vp,
        "fp": fp,
        "fn": fn,
        "vn": mc["vn"] * escala,
        "confirmaciones": vp + fp,
        "confirmaciones_evitadas_vs_todos": 1000.0 - (vp + fp),
    }


def costos_estrategias(coh: dict[str, float], prev: float, costos: dict[str, Any]) -> dict[str, float]:
    c_conf = costos["costo_confirmacion_manguito_usd"]
    c_ev = costos["costo_evento_no_detectado_usd"]
    return {
        "manguito_a_todos": 1000.0 * c_conf,
        "nada": 1000.0 * prev * c_ev,
        "modelo": coh["confirmaciones"] * c_conf + coh["fn"] * c_ev,
    }


def sensibilidad_costos(
    df: pd.DataFrame,
    umbral: float,
    costos: dict[str, Any],
    cortes_ref: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    ag = agregar_por_paciente(df)
    y_bin = (ag["y"] >= umbral).astype(int).to_numpy()
    filas = []
    prev = float(y_bin.mean())
    for r in COCIENTES_COSTO:
        corte = (
            float(cortes_ref[r])
            if cortes_ref is not None
            else elegir_cortes(y_bin, ag["pred"].to_numpy(), float(r), 1.0)["costo_min"]
        )
        coh = cohorte_1000(df, umbral, corte)
        c = costos_estrategias(coh, prev, costos)
        filas.append(
            {
                "cociente_cfn_cfp": r,
                "corte_costo_min": corte,
                "corte_origen": "dev" if cortes_ref is None else "dev (aplicado a test)",
                "costo_relativo_modelo": coh["fn"] * r + coh["fp"],
                "costo_relativo_todos": (1000 - 1000 * prev) * 1.0,
                "costo_relativo_nada": 1000 * prev * r,
                **{f"usd_{k}": v for k, v in c.items()},
            }
        )
    return filas


def latencia_inferencia(cfg: ConfigFase4, escalon: str, n: int = 1000) -> dict[str, Any]:
    from src.modeling.escalera_modelos import ajustar_escalon, predecir_escalon

    try:
        abt = cargar_abt_fase4(cfg)
    except (FileNotFoundError, ValueError) as exc:
        return {"estado": f"pendiente: {exc}"}
    train = abt[abt["split"] == "train"]
    val = abt[abt["split"] == "val"]
    if train.empty or val.empty:
        return {"estado": "pendiente: faltan train/val en la ABT"}
    modelo = ajustar_escalon(escalon, train, target=cfg.fase3.target, semilla=cfg.semilla, verbose=False)
    muestras = val.sample(n=min(n, len(val)), random_state=cfg.semilla)
    tiempos = []
    for i in range(len(muestras)):
        fila = muestras.iloc[[i]]
        t0 = time.perf_counter()
        predecir_escalon(modelo, fila)
        tiempos.append(1e3 * (time.perf_counter() - t0))
    t = np.asarray(tiempos)
    return {
        "n_ventanas": len(t),
        "p50_ms": float(np.percentile(t, 50)),
        "p95_ms": float(np.percentile(t, 95)),
        "nota": "solo modelo + preproceso tabular; sin filtros ni SQI",
    }


def figura_curva_decision(cd: dict[str, Any], umbral: float, ruta: Path, titulo: str):
    plt = plt_sin_pantalla()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(cd["pts"], cd["modelo"], label="Modelo")
    ax.plot(cd["pts"], cd["todos"], "--", label="Confirmar a todos")
    ax.plot(cd["pts"], cd["ninguno"], ":", color="k", label="Ninguno")
    lo = min(min(cd["modelo"]), 0) - 0.02
    ax.set_ylim(lo, max(cd["prevalencia"], max(cd["modelo"])) + 0.05)
    ax.set_xlabel("Umbral de probabilidad pt")
    ax.set_ylabel("Beneficio neto")
    ax.set_title(f"{titulo} · HTA ≥ {int(umbral)} (prev. {cd['prevalencia']:.2f})")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def figura_matriz(mc: dict[str, int], ruta: Path, titulo: str):
    plt = plt_sin_pantalla()
    m = np.array([[mc["vn"], mc["fp"]], [mc["fn"], mc["vp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["pred no HTA", "pred HTA"])
    ax.set_yticks([0, 1], ["real no HTA", "real HTA"])
    ax.set_title(titulo, fontsize=9)
    return guardar_figura(fig, ruta)


def figura_costos(sens: list[dict[str, float]], ruta: Path, umbral: float):
    plt = plt_sin_pantalla()
    t = pd.DataFrame(sens)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(t["cociente_cfn_cfp"], t["costo_relativo_modelo"], "o-", label="Modelo (costo mínimo)")
    ax.plot(t["cociente_cfn_cfp"], t["costo_relativo_todos"], "s--", label="Confirmar a todos")
    ax.plot(t["cociente_cfn_cfp"], t["costo_relativo_nada"], "^:", label="Nada")
    ax.set_xscale("log")
    ax.set_xticks(list(COCIENTES_COSTO), [str(c) for c in COCIENTES_COSTO])
    ax.set_xlabel("C_FN / C_FP")
    ax.set_ylabel("Costo relativo por 1000 pacientes")
    ax.set_title(f"Sensibilidad del costo · HTA ≥ {int(umbral)}")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def ejecutar(cfg: ConfigFase4, medir_latencia: bool = True) -> dict[str, Any]:
    from src.evaluation.config_fase4 import cargar_json
    from src.evaluation.validez_tecnica import parametros_incertidumbre

    cfg.preparar()
    oof = cargar_oof(cfg)
    escalon, origen = escalon_seleccionado(cfg, oof, con_origen=True)
    oof_sel = oof[oof["escalon"] == escalon].reset_index(drop=True)
    test = cargar_test(cfg)
    costos = leer_costos(cfg.costos)
    tec = cargar_json(cfg.out_dir / "validez_tecnica.json") or {}
    sigma = (tec.get("parametros_inferencia") or parametros_incertidumbre(oof_sel, cfg.alfa))[
        "sigma_residuos"
    ]

    cortes = cortes_por_umbral(oof_sel, cfg.umbrales_hta, costos, nivel="paciente")
    out: dict[str, Any] = {
        "escalon": escalon,
        "origen_seleccion": origen,
        "costos": costos,
        "sigma_residuos_oof": sigma,
        "criterio_operativo": CRITERIO_OPERATIVO,
        "cortes_congelados": cortes,
        "nivel_cortes": "paciente",
        "cortes_congelados_ventana": cortes_por_umbral(
            oof_sel, cfg.umbrales_hta, costos, nivel="ventana"
        ),
        "por_umbral": {},
    }
    figuras = []
    conjuntos = {"dev": oof_sel}
    if test is not None and not test.empty:
        conjuntos["test"] = test
    else:
        out["test"] = "pendiente: corra --fase 3 --pasos cierre"

    for u_txt, cs in cortes.items():
        u = float(u_txt)
        res_u: dict[str, Any] = {}
        cortes_sens_dev: dict[int, float] | None = None
        for nombre, df in conjuntos.items():
            r: dict[str, Any] = {
                crit: evaluar_corte(df, u, corte, cfg.n_bootstrap, cfg.semilla)
                for crit, corte in cs.items()
            }
            cd = curva_decision(df, u, sigma)
            r["curva_decision"] = cd
            coh = cohorte_1000(df, u, cs["costo_min"])
            r["cohorte_1000_costo_min"] = coh
            r["costos_por_1000"] = costos_estrategias(coh, cd["prevalencia"], costos)
            if nombre == "dev":
                sens = sensibilidad_costos(df, u, costos)
                cortes_sens_dev = {f["cociente_cfn_cfp"]: f["corte_costo_min"] for f in sens}
            else:
                sens = sensibilidad_costos(df, u, costos, cortes_ref=cortes_sens_dev)
            r["sensibilidad_costos"] = sens
            res_u[nombre] = r
            figuras.append(
                figura_curva_decision(cd, u, cfg.figura_dir / f"curva_decision_{u_txt}_{nombre}.png", nombre)
            )
            figuras.append(
                figura_matriz(
                    r[CRITERIO_OPERATIVO]["matriz_paciente"],
                    cfg.figura_dir / f"matriz_confusion_{u_txt}_{nombre}.png",
                    f"{nombre} · HTA ≥ {u_txt} · corte {CRITERIO_OPERATIVO} "
                    f"{cs[CRITERIO_OPERATIVO]:.1f} mmHg (pacientes)",
                )
            )
            if nombre == "dev":
                figuras.append(
                    figura_costos(r["sensibilidad_costos"], cfg.figura_dir / f"costos_sensibilidad_{u_txt}.png", u)
                )
        out["por_umbral"][u_txt] = res_u

    out["costo_operacional"] = (
        {"latencia": latencia_inferencia(cfg, escalon)} if medir_latencia else {"latencia": "omitida"}
    )
    out["figuras"] = [f.name for f in figuras if f]
    return out


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso, sha256_archivo
    from src.evaluation.tablas_latex import tabla_umbrales

    p = argparse.ArgumentParser(description="Fase 4 - Paso 6: validez clínica y operacional")
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--sin-latencia", action="store_true")
    args = p.parse_args(argv)
    cfg = ConfigFase4() if args.n_bootstrap is None else ConfigFase4(n_bootstrap=args.n_bootstrap)
    try:
        res = ejecutar(cfg, medir_latencia=not args.sin_latencia)
    except EntradaFaltanteError as exc:
        print(f"ERROR: {exc}")
        return 1
    ruta = guardar_json(cfg.out_dir / "validez_clinica.json", res)
    tabla = tabla_umbrales(cfg)
    registrar_paso(
        cfg,
        "validez_clin",
        {"cortes": res["cortes_congelados"]},
        {"costos": res["costos"], "criterio_operativo": CRITERIO_OPERATIVO},
        [ruta, tabla, *[cfg.figura_dir / f for f in res["figuras"]]],
        hash_datos=sha256_archivo(cfg.oof),
    )
    print(f"[validez_clin] {ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
