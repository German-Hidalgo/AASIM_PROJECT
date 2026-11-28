from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.config_fase4 import guardar_figura, plt_sin_pantalla
from src.evaluation.curvas import discriminacion, figura_pr, figura_roc
from src.evaluation.estadistica import agregar_por_paciente, bootstrap_por_paciente, ic_a_dict
from src.evaluation.validez_clinica import matriz_confusion, metricas_operativas
from src.fase5.config_fase5 import (
    ERROR,
    OK,
    ConfigFase5,
    EntradaFaltanteError,
    cargar_conjuntos,
    cargar_parametros_congelados,
    escribir_json_atomico,
)
from src.modeling.config import CLASES_SBP_BORDES, CLASES_SBP_NOMBRES

VARIABLES_CURVAS: tuple[str, ...] = (
    "sexo",
    "edad",
    "fuente",
    "calidad_senal",
    "frecuencia_cardiaca",
    "ppg_completo",
)


def matrices_binarias(df: pd.DataFrame, cortes: dict[str, dict[str, float]]) -> dict[str, Any]:
    ag = agregar_por_paciente(df)
    out: dict[str, Any] = {}
    for u_txt, cs in cortes.items():
        u = float(u_txt)
        out[u_txt] = {}
        for crit, corte in cs.items():
            mp = matriz_confusion(ag["y"] >= u, ag["pred"] >= corte)
            mv = matriz_confusion(df["y_true"] >= u, df["y_pred"] >= corte)
            out[u_txt][crit] = {
                "corte_mmhg": corte,
                "paciente": {"matriz": mp, **metricas_operativas(mp)},
                "ventana": {"matriz": mv, **metricas_operativas(mv)},
            }
    return out


def clases_pas(x: np.ndarray | pd.Series) -> pd.Series:
    bordes = list(CLASES_SBP_BORDES)
    v = np.clip(np.asarray(x, dtype=float), bordes[0], bordes[-1] - 1e-6)
    return pd.Series(pd.cut(v, bins=bordes, labels=list(CLASES_SBP_NOMBRES), right=False)).astype(str)


def kappa_cuadratico(y: pd.Series, p: pd.Series) -> tuple[float | None, str | None]:
    from sklearn.metrics import cohen_kappa_score

    etiquetas = list(CLASES_SBP_NOMBRES)
    if len(y) == 0:
        return None, "sin pacientes"
    if (y == p).all():
        return 1.0, None
    yc = y.map({c: i for i, c in enumerate(etiquetas)})
    pc = p.map({c: i for i, c in enumerate(etiquetas)})
    k = cohen_kappa_score(yc, pc, weights="quadratic", labels=list(range(len(etiquetas))))
    if not np.isfinite(k):
        return None, "kappa indefinido (una sola clase)"
    return float(k), None


def matriz_tres_clases(df: pd.DataFrame) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix

    ag = agregar_por_paciente(df)
    y = clases_pas(ag["y"])
    p = clases_pas(ag["pred"])
    etiquetas = list(CLASES_SBP_NOMBRES)
    m = confusion_matrix(y, p, labels=etiquetas)
    filas = m.sum(axis=1, keepdims=True)
    norm = np.divide(m, filas, out=np.zeros_like(m, dtype=float), where=filas > 0)
    k, motivo = kappa_cuadratico(y, p)
    cruce = ((y == "hipertensa") & (p == "normotenso")) | ((y == "normotenso") & (p == "hipertensa"))
    return {
        "bordes": "clínicos fijos (CLASES_SBP_BORDES)",
        "etiquetas": etiquetas,
        "matriz": m.tolist(),
        "matriz_normalizada_fila": norm.tolist(),
        "n_pacientes": int(m.sum()),
        "kappa_cuadratico": k,
        "kappa_motivo": motivo,
        "tasa_cruce_grave": float(cruce.mean()) if len(cruce) else None,
        "n_cruces_graves": int(cruce.sum()),
    }


def tabla_lift_gain(y_bin: np.ndarray, score: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    y_bin = np.asarray(y_bin, dtype=int)
    score = np.asarray(score, dtype=float)
    orden = np.argsort(-score, kind="stable")
    grupos = np.array_split(orden, n_bins)
    total_pos = max(int(y_bin.sum()), 1)
    prev = y_bin.mean() if y_bin.size else float("nan")
    filas = []
    acum_pos = acum_n = 0
    for i, g in enumerate(grupos, start=1):
        pos = int(y_bin[g].sum())
        acum_pos += pos
        acum_n += len(g)
        tasa = pos / len(g) if len(g) else float("nan")
        filas.append(
            {
                "decil": i,
                "n": len(g),
                "positivos": pos,
                "tasa": tasa,
                "lift": tasa / prev if prev > 0 else float("nan"),
                "gain_acum": acum_pos / total_pos,
                "frac_poblacion_acum": acum_n / max(len(y_bin), 1),
            }
        )
    return pd.DataFrame(filas)


def gain_en(y_bin: np.ndarray, score: np.ndarray, frac: float) -> float:
    y_bin = np.asarray(y_bin, dtype=int)
    n = len(y_bin)
    k = int(np.ceil(frac * n))
    orden = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    tot = y_bin.sum()
    return float(y_bin[orden[:k]].sum() / tot) if tot > 0 else float("nan")


def lift_en(y_bin: np.ndarray, score: np.ndarray, frac: float) -> float:
    y_bin = np.asarray(y_bin, dtype=int)
    k = int(np.ceil(frac * len(y_bin)))
    orden = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    prev = y_bin.mean()
    return float(y_bin[orden[:k]].mean() / prev) if prev > 0 and k > 0 else float("nan")


def eventos_raros(cfg: ConfigFase5) -> dict[str, tuple[float, str]]:
    ev = {}
    for u in cfg.umbrales_raros:
        ev[f"pas_mayor_{int(u)}"] = (u, "mayor")
    ev[f"pas_menor_{int(cfg.umbral_hipotension)}"] = (cfg.umbral_hipotension, "menor")
    return ev


def _evento_y_score(ag: pd.DataFrame, u: float, sentido: str) -> tuple[np.ndarray, np.ndarray]:
    if sentido == "mayor":
        return (ag["y"] >= u).astype(int).to_numpy(), ag["pred"].to_numpy(float)
    return (ag["y"] < u).astype(int).to_numpy(), -ag["pred"].to_numpy(float)


def analizar_evento(
    df: pd.DataFrame, u: float, sentido: str, cfg: ConfigFase5, semilla: int
) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    ag = agregar_por_paciente(df)
    y_bin, score = _evento_y_score(ag, u, sentido)
    pos = int(y_bin.sum())
    prev = float(y_bin.mean()) if y_bin.size else float("nan")
    base: dict[str, Any] = {"umbral": u, "sentido": sentido, "prevalencia": prev, "n_positivos": pos}
    if pos < 5:
        return {**base, "estado": "insuficiente"}
    if prev >= cfg.prevalencia_rara:
        return {**base, "estado": "no_raro"}

    def _f(d: pd.DataFrame) -> dict[str, float]:
        a = agregar_por_paciente(d)
        yb, sc = _evento_y_score(a, u, sentido)
        if yb.sum() == 0:
            return {"lift_10": float("nan"), "gain_10": float("nan"), "gain_20": float("nan")}
        return {"lift_10": lift_en(yb, sc, 0.10), "gain_10": gain_en(yb, sc, 0.10), "gain_20": gain_en(yb, sc, 0.20)}

    ic = ic_a_dict(bootstrap_por_paciente(df, _f, n=cfg.n_bootstrap, semilla=semilla, alfa=cfg.alfa_ic))
    tabla = tabla_lift_gain(y_bin, score)
    return {
        **base,
        "estado": "ok",
        "auc": float(roc_auc_score(y_bin, score)),
        "ap": float(average_precision_score(y_bin, score)),
        "lift_10": ic["lift_10"],
        "gain_10": ic["gain_10"],
        "gain_20": ic["gain_20"],
        "tabla": tabla.to_dict(orient="records"),
    }


def figura_gain(ev: dict[str, Any], nombre: str, ruta):
    plt = plt_sin_pantalla()
    t = pd.DataFrame(ev["tabla"])
    x = np.r_[0, t["frac_poblacion_acum"].to_numpy()]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(x, np.r_[0, t["gain_acum"].to_numpy()], "o-", label="Modelo")
    ax.plot([0, 1], [0, 1], "k:", label="Azar")
    prev = ev["prevalencia"]
    ax.plot([0, prev, 1], [0, 1, 1], "--", color="gray", label="Perfecto")
    ax.set_xlabel("Fracción de pacientes revisados (por PAS predicha)")
    ax.set_ylabel("Fracción de eventos capturados")
    ax.set_title(f"Gain · {nombre} (prev. {prev:.3f})")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def figura_lift(ev: dict[str, Any], nombre: str, ruta):
    plt = plt_sin_pantalla()
    t = pd.DataFrame(ev["tabla"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(t["decil"], t["lift"], color="#4C72B0")
    ax.axhline(1.0, color="k", ls=":", label="Azar (lift = 1)")
    ax.set_xlabel("Decil de PAS predicha (1 = mayor riesgo)")
    ax.set_ylabel("Lift")
    ax.set_title(f"Lift · {nombre}")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def figura_matriz_3(m3: dict[str, Any], ruta, titulo: str):
    plt = plt_sin_pantalla()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, datos, fmt, tit in (
        (a1, np.asarray(m3["matriz"]), "d", "absoluta"),
        (a2, np.asarray(m3["matriz_normalizada_fila"]), ".2f", "normalizada por fila"),
    ):
        ax.imshow(datos, cmap="Blues")
        for (i, j), v in np.ndenumerate(datos):
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=8)
        ax.set_xticks(range(3), m3["etiquetas"], fontsize=7)
        ax.set_yticks(range(3), m3["etiquetas"], fontsize=7)
        ax.set_xlabel("Predicha")
        ax.set_ylabel("Real")
        ax.set_title(tit, fontsize=9)
    k = m3["kappa_cuadratico"]
    fig.suptitle(f"{titulo} · kappa cuadrático {k:.2f}" if k is not None else titulo)
    return guardar_figura(fig, ruta)


def figura_matriz_binaria(mc: dict[str, int], ruta, titulo: str):
    plt = plt_sin_pantalla()
    m = np.array([[mc["vn"], mc["fp"]], [mc["fn"], mc["vp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["pred no", "pred sí"])
    ax.set_yticks([0, 1], ["real no", "real sí"])
    ax.set_title(titulo, fontsize=8)
    return guardar_figura(fig, ruta)


def curvas_por_estrato(
    df: pd.DataFrame, p: pd.DataFrame, nombre: str, cfg: ConfigFase5, semilla: int
) -> tuple[dict[str, Any], list]:
    from src.fase5.estratificacion import estado_estrato

    plt = plt_sin_pantalla()
    out: dict[str, Any] = {}
    figs = []
    for k, var in enumerate(v for v in VARIABLES_CURVAS if v in p.columns):
        validos = {}
        for e, sub in p.groupby(var, dropna=True):
            pos = int((sub["y"] >= 140).sum())
            neg = len(sub) - pos
            if estado_estrato(len(sub), cfg) != "ok" or pos < cfg.min_positivos or neg < cfg.min_positivos:
                continue
            validos[str(e)] = df[df["subject_id"].isin(sub.index)]
        res = {
            e: discriminacion(d, 140.0, cfg.n_bootstrap, semilla + k, cfg.alfa_ic).get("por_paciente")
            for e, d in validos.items()
        }
        out[var] = res if res else "sin estratos con suficientes positivos y negativos"
        if not validos:
            continue
        for tipo in ("roc", "pr"):
            fig, ax = plt.subplots(figsize=(5.5, 5))
            for e, d in validos.items():
                auc = (res[e] or {}).get("auc", {}).get("est")
                etiq = f"{e} (AUC {auc:.2f})" if auc is not None else e
                if tipo == "roc":
                    figura_roc(d, 140.0, [], None, "", ax=ax, etiqueta=etiq)
                else:
                    figura_pr(d, 140.0, None, "", ax=ax, etiqueta=e)
            if tipo == "roc":
                ax.plot([0, 1], [0, 1], "k:", lw=1)
                ax.set_xlabel("1 - especificidad")
                ax.set_ylabel("Sensibilidad")
            else:
                ax.set_xlabel("Sensibilidad")
                ax.set_ylabel("Precisión (VPP)")
            ax.set_title(f"{tipo.upper()} por {var} · HTA ≥ 140 · {nombre}")
            ax.legend(fontsize=7)
            figs.append(guardar_figura(fig, cfg.figura_dir / f"{tipo}_estratos_{var}_{nombre}.png"))
    return out, figs


def ejecutar(cfg: ConfigFase5, con_tecnicas: bool = True) -> dict[str, Any]:
    from src.fase5.estratificacion import tabla_estratos, variables_tecnicas

    cfg.preparar()
    escalon, origen, conjuntos = cargar_conjuntos(cfg)
    par = cargar_parametros_congelados(cfg)
    cortes = par.get("cortes") or {}
    tecnicas, _ = variables_tecnicas(conjuntos, cfg) if con_tecnicas else ({}, {})
    out: dict[str, Any] = {
        "escalon": escalon,
        "origen_seleccion": origen,
        "parametros_congelados": par,
        "conjuntos": {},
    }
    figs = []
    for k, (nombre, df) in enumerate(conjuntos.items()):
        if df is None:
            out["conjuntos"][nombre] = "pendiente: corra --fase 3 --pasos cierre"
            continue
        sem = cfg.semilla + 1000 * k
        res: dict[str, Any] = {"binaria": matrices_binarias(df, cortes), "tres_clases": matriz_tres_clases(df)}
        crit = par.get("criterio_operativo", "sens_090")
        for u_txt, por_crit in res["binaria"].items():
            if crit in por_crit:
                figs.append(
                    figura_matriz_binaria(
                        por_crit[crit]["paciente"]["matriz"],
                        cfg.figura_dir / f"matriz_binaria_{u_txt}_{nombre}.png",
                        f"{nombre} · HTA ≥ {u_txt} · corte {crit} {por_crit[crit]['corte_mmhg']:.1f} (pacientes)",
                    )
                )
        figs.append(figura_matriz_3(res["tres_clases"], cfg.figura_dir / f"matriz_3clases_{nombre}.png", nombre))
        p = tabla_estratos(df, par.get("q_90"), tecnicas.get(nombre))
        res["roc_pr_estratos"], f_est = curvas_por_estrato(df, p, nombre, cfg, sem)
        figs += f_est
        res["eventos_raros"] = {}
        for ev, (u, sentido) in eventos_raros(cfg).items():
            r = analizar_evento(df, u, sentido, cfg, sem + 7)
            res["eventos_raros"][ev] = r
            if r["estado"] == "ok":
                figs.append(figura_gain(r, ev, cfg.figura_dir / f"gain_{ev}_{nombre}.png"))
                figs.append(figura_lift(r, ev, cfg.figura_dir / f"lift_{ev}_{nombre}.png"))
        out["conjuntos"][nombre] = res
    out["figuras"] = [f.name for f in figs if f]
    return out


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso
    from src.fase5.tablas_latex_f5 import tabla_confusion, tabla_lift_gain_tex

    p = argparse.ArgumentParser(description="Fase 5 - Paso 2: matrices, ROC/PR por estrato y lift/gain")
    p.add_argument("--n-bootstrap", type=int, default=None)
    args = p.parse_args(argv)
    cfg = ConfigFase5() if args.n_bootstrap is None else ConfigFase5(n_bootstrap=args.n_bootstrap)
    try:
        res = ejecutar(cfg)
    except EntradaFaltanteError as exc:
        print(f"ERROR: {exc}")
        return ERROR
    ruta = escribir_json_atomico(cfg.out_dir / "clasificacion.json", res)
    tablas = [tabla_confusion(cfg), tabla_lift_gain_tex(cfg)]
    test = res["conjuntos"].get("test")
    registrar_paso(
        cfg.fase4,
        "clasificacion",
        {"kappa_test": test["tres_clases"]["kappa_cuadratico"] if isinstance(test, dict) else None},
        {"umbrales_raros": list(cfg.umbrales_raros), "hipotension": cfg.umbral_hipotension},
        [ruta, *tablas, *[cfg.figura_dir / f for f in res["figuras"]]],
        fase=5,
    )
    print(f"[clasificacion] {ruta}")
    return OK


if __name__ == "__main__":
    sys.exit(main())
