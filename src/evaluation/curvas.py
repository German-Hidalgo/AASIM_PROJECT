from __future__ import annotations

import argparse
import sys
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
    modelos_por_pliegue,
    plt_sin_pantalla,
    semilla_escalera,
)
from src.evaluation.estadistica import agregar_por_paciente, bootstrap_por_paciente, ic_a_dict

FRACCIONES_PACIENTES: tuple[float, ...] = (0.10, 0.20, 0.40, 0.60, 0.80, 1.00)
REJILLA_FPR = np.linspace(0.0, 1.0, 101)


def _auc_ap(y_bin: np.ndarray, score: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {
        "auc": float(roc_auc_score(y_bin, score)),
        "ap": float(average_precision_score(y_bin, score)),
    }


def discriminacion(
    df: pd.DataFrame, umbral: float, n_boot: int, semilla: int, alfa: float = 0.05
) -> dict[str, Any]:

    def _pac(d: pd.DataFrame) -> dict[str, float]:
        ag = agregar_por_paciente(d)
        return _auc_ap((ag["y"] >= umbral).astype(int), ag["pred"])

    def _ven(d: pd.DataFrame) -> dict[str, float]:
        return _auc_ap((d["y_true"] >= umbral).astype(int), d["y_pred"])

    ag = agregar_por_paciente(df)
    y_pac = (ag["y"] >= umbral).astype(int)
    if y_pac.nunique() < 2:
        return {"estado": "indefinido: una sola clase"}
    return {
        "prevalencia_paciente": float(y_pac.mean()),
        "prevalencia_ventana": float((df["y_true"] >= umbral).mean()),
        "por_paciente": ic_a_dict(bootstrap_por_paciente(df, _pac, n=n_boot, semilla=semilla, alfa=alfa)),
        "por_ventana": ic_a_dict(bootstrap_por_paciente(df, _ven, n=n_boot, semilla=semilla + 1, alfa=alfa)),
    }


def roc_por_pliegue(oof_sel: pd.DataFrame, umbral: float) -> list[np.ndarray]:
    from sklearn.metrics import roc_curve

    curvas = []
    for _, d in oof_sel.groupby("pliegue"):
        ag = agregar_por_paciente(d)
        y = (ag["y"] >= umbral).astype(int)
        if y.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(y, ag["pred"])
        c = np.interp(REJILLA_FPR, fpr, tpr)
        c[0] = 0.0
        curvas.append(c)
    return curvas


def figura_roc(
    df: pd.DataFrame,
    umbral: float,
    curvas: list[np.ndarray],
    ruta,
    titulo: str,
    ax=None,
    etiqueta: str | None = None,
):
    from sklearn.metrics import roc_curve

    plt = plt_sin_pantalla()
    ag = agregar_por_paciente(df)
    y = (ag["y"] >= umbral).astype(int)
    propio = ax is None
    if propio:
        fig, ax = plt.subplots(figsize=(5.5, 5))
    if y.nunique() == 2:
        fpr, tpr, _ = roc_curve(y, ag["pred"])
        ax.plot(
            fpr,
            tpr,
            label=etiqueta or ("Pacientes (todas las OOF)" if curvas else "Pacientes"),
        )
    if len(curvas) > 1:
        c = np.vstack(curvas)
        m, s = c.mean(axis=0), c.std(axis=0, ddof=1)
        ax.plot(REJILLA_FPR, m, "--", label=f"Media de {len(curvas)} pliegues")
        ax.fill_between(REJILLA_FPR, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), alpha=0.15)
    if not propio:
        return None
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="Azar")
    ax.set_xlabel("1 - especificidad")
    ax.set_ylabel("Sensibilidad")
    ax.set_title(f"ROC · HTA ≥ {int(umbral)} · {titulo}")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def figura_pr(
    df: pd.DataFrame, umbral: float, ruta, titulo: str, ax=None, etiqueta: str | None = None
):
    from sklearn.metrics import precision_recall_curve

    plt = plt_sin_pantalla()
    ag = agregar_por_paciente(df)
    y = (ag["y"] >= umbral).astype(int)
    if y.nunique() < 2:
        return None
    prec, rec, _ = precision_recall_curve(y, ag["pred"])
    if ax is not None:
        ax.plot(rec, prec, label=etiqueta or f"Pacientes (prev. {y.mean():.2f})")
        return None
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(rec, prec, label="Pacientes")
    ax.axhline(y.mean(), ls=":", color="k", label=f"Línea base = prevalencia ({y.mean():.2f})")
    ax.set_xlabel("Sensibilidad (recall)")
    ax.set_ylabel("Precisión (VPP)")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"PR · HTA ≥ {int(umbral)} · {titulo}")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def curva_aprendizaje(
    dev: pd.DataFrame,
    oof_sel: pd.DataFrame,
    escalon: str,
    target: str,
    semilla: int,
    fracciones: tuple[float, ...] = FRACCIONES_PACIENTES,
) -> pd.DataFrame:
    from src.modeling.escalera_modelos import ajustar_escalon, predecir_escalon
    from src.modeling.validacion_cruzada import mae_por_paciente

    filas = []
    sujetos_dev = dev["subject_id"].astype(str)
    for k in sorted(oof_sel["pliegue"].dropna().unique()):
        val_s = set(oof_sel.loc[oof_sel["pliegue"] == k, "subject_id"])
        es_val = sujetos_dev.isin(val_s)
        tr_pac = np.array(sorted(set(sujetos_dev[~es_val])))
        val_df = dev.loc[es_val]
        rng = np.random.default_rng(semilla + int(k))
        orden = rng.permutation(tr_pac)
        for f in fracciones:
            n = max(5, int(np.ceil(f * len(orden))))
            sub = set(orden[:n])
            tr_df = dev.loc[sujetos_dev.isin(sub)]
            try:
                m = ajustar_escalon(escalon, tr_df, target=target, semilla=semilla + int(k), verbose=False)
            except ValueError:
                continue
            filas.append(
                {
                    "pliegue": int(k),
                    "fraccion": f,
                    "n_pacientes_train": len(sub),
                    "mae_train": mae_por_paciente(
                        tr_df[target].to_numpy(float), predecir_escalon(m, tr_df), tr_df["subject_id"].astype(str).to_numpy()
                    ),
                    "mae_val": mae_por_paciente(
                        val_df[target].to_numpy(float), predecir_escalon(m, val_df), val_df["subject_id"].astype(str).to_numpy()
                    ),
                }
            )
    return pd.DataFrame(filas)


def diagnostico_aprendizaje(curva: pd.DataFrame) -> dict[str, Any]:
    if curva.empty:
        return {"estado": "sin datos"}
    r = curva.groupby("fraccion").agg(
        mae_train=("mae_train", "mean"),
        mae_train_de=("mae_train", "std"),
        mae_val=("mae_val", "mean"),
        mae_val_de=("mae_val", "std"),
        n_pacientes_train=("n_pacientes_train", "mean"),
    ).reset_index()
    v = r["mae_val"].to_numpy()
    sigue_bajando = bool(len(v) >= 2 and v[-1] < v[-2] * 0.99)
    return {
        "tabla": r.to_dict(orient="records"),
        "conclusion": (
            "limitado por datos: la curva de validación sigue bajando al 100 %"
            if sigue_bajando
            else "meseta: más pacientes del mismo tipo probablemente no ayudan"
        ),
        "brecha_final_mmhg": float(r["mae_val"].iloc[-1] - r["mae_train"].iloc[-1]),
    }


def figura_aprendizaje(curva: pd.DataFrame, ruta, escalon: str):
    plt = plt_sin_pantalla()
    r = curva.groupby("fraccion").agg(["mean", "std"])
    x = r.index.to_numpy() * 100
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for col, etiqueta in (("mae_train", "Train"), ("mae_val", "Validación")):
        m, s = r[(col, "mean")].to_numpy(), r[(col, "std")].fillna(0).to_numpy()
        ax.plot(x, m, "o-", label=etiqueta)
        ax.fill_between(x, m - s, m + s, alpha=0.15)
    ax.set_xlabel("% de pacientes de entrenamiento")
    ax.set_ylabel("MAE por paciente (mmHg)")
    ax.set_title(f"Curva de aprendizaje · {escalon}")
    ax.legend()
    return guardar_figura(fig, ruta)


def calibracion_regresion(y: np.ndarray, pred: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    b, a = np.polyfit(pred, y, 1) if np.ptp(pred) > 0 else (float("nan"), float("nan"))
    b_inv = float(np.polyfit(y, pred, 1)[0]) if np.ptp(y) > 0 else float("nan")
    bins = pd.qcut(pred, q=min(n_bins, len(np.unique(pred))), duplicates="drop")
    t = pd.DataFrame({"y": y, "pred": pred, "bin": bins}).groupby("bin", observed=True).agg(
        pred_media=("pred", "mean"), y_media=("y", "mean"), n=("y", "size")
    )
    return {
        "intercepto_a": float(a),
        "pendiente_b": float(b),
        "pendiente_pred_sobre_real": b_inv,
        "regresion_a_la_media": bool(np.isfinite(b_inv) and b_inv < 0.9),
        "deciles": t.reset_index(drop=True).to_dict(orient="records"),
    }


def bland_altman(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    d = np.asarray(pred, float) - np.asarray(y, float)
    sesgo, de = float(d.mean()), float(d.std(ddof=1))
    return {"sesgo": sesgo, "de": de, "lim_inf": sesgo - 1.96 * de, "lim_sup": sesgo + 1.96 * de}


def ece(prob: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    bins = np.clip((prob * n_bins).astype(int), 0, n_bins - 1)
    return float(
        sum(
            abs(y[bins == b].mean() - prob[bins == b].mean()) * (bins == b).mean()
            for b in range(n_bins)
            if (bins == b).any()
        )
    )


def confiabilidad(prob: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    bins = np.clip((prob * n_bins).astype(int), 0, n_bins - 1)
    tabla = [
        {"bin": int(b), "prob_media": float(prob[bins == b].mean()), "frec_obs": float(y[bins == b].mean()), "n": int((bins == b).sum())}
        for b in range(n_bins)
        if (bins == b).any()
    ]
    return {"brier": float(np.mean((prob - y) ** 2)), "ece": ece(prob, y, n_bins), "tabla": tabla}


def figura_calibracion_reg(cal: dict[str, Any], ruta, titulo: str):
    plt = plt_sin_pantalla()
    t = pd.DataFrame(cal["deciles"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(t["pred_media"], t["y_media"], "o-", label="Deciles de ŷ")
    lo = float(min(t["pred_media"].min(), t["y_media"].min()))
    hi = float(max(t["pred_media"].max(), t["y_media"].max()))
    ax.plot([lo, hi], [lo, hi], "k:", label="Diagonal")
    ax.set_xlabel("PAS predicha media (mmHg)")
    ax.set_ylabel("PAS real media (mmHg)")
    ax.set_title(
        f"{titulo} · y=a+b·ŷ: b = {cal['pendiente_b']:.2f} · ŷ sobre y: {cal['pendiente_pred_sobre_real']:.2f}"
    )
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def figura_bland_altman(y, pred, ba: dict[str, float], ruta, titulo: str):
    plt = plt_sin_pantalla()
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter((y + pred) / 2, pred - y, s=6, alpha=0.4)
    for v, est in ((ba["sesgo"], "-"), (ba["lim_inf"], "--"), (ba["lim_sup"], "--")):
        ax.axhline(v, ls=est, color="C3")
    ax.set_xlabel("(PAS real + PAS predicha) / 2 (mmHg)")
    ax.set_ylabel("Predicha - real (mmHg)")
    ax.set_title(f"Bland-Altman · {titulo} · sesgo {ba['sesgo']:.1f}, LoA ±{1.96 * ba['de']:.1f}")
    return guardar_figura(fig, ruta)


def figura_confiabilidad(conf: dict[str, Any], ruta, titulo: str):
    plt = plt_sin_pantalla()
    t = pd.DataFrame(conf["tabla"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(t["prob_media"], t["frec_obs"], "o-", label="Modelo")
    ax.plot([0, 1], [0, 1], "k:", label="Perfecta")
    ax.set_xlabel("Probabilidad predicha de HTA")
    ax.set_ylabel("Frecuencia observada")
    ax.set_title(f"{titulo} · Brier {conf['brier']:.3f} · ECE {conf['ece']:.3f}")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def familia(col: str) -> str:
    partes = col.split("_")
    return "_".join(partes[:2]) if len(partes) > 1 else col


def importancia_permutacion(
    modelos: list[tuple[int, Any, pd.DataFrame]],
    target: str,
    semilla: int,
    n_repeats: int = 10,
    por_familia: bool = False,
) -> pd.DataFrame:
    from src.modeling.escalera_modelos import predecir_escalon
    from src.modeling.validacion_cruzada import mae_por_paciente

    filas = []
    for k, modelo, val in modelos:
        if val.empty:
            continue
        y = val[target].to_numpy(float)
        suj = val["subject_id"].astype(str).to_numpy()
        base = mae_por_paciente(y, predecir_escalon(modelo, val), suj)
        grupos: dict[str, list[str]] = {}
        for c in modelo.columnas:
            grupos.setdefault(familia(c) if por_familia else c, []).append(c)
        rng = np.random.default_rng(semilla + k)
        for nombre, cols in grupos.items():
            aumentos = []
            for _ in range(n_repeats):
                perm = rng.permutation(len(val))
                v2 = val.copy()
                v2[cols] = val[cols].to_numpy()[perm]
                aumentos.append(mae_por_paciente(y, predecir_escalon(modelo, v2), suj) - base)
            filas.append({"pliegue": k, "variable": nombre, "aumento_mae": float(np.mean(aumentos))})
    t = pd.DataFrame(filas)
    if t.empty:
        return t
    return (
        t.groupby("variable")["aumento_mae"]
        .agg(media="mean", de="std")
        .reset_index()
        .sort_values("media", ascending=False)
    )


def importancia_nativa(modelos: list[tuple[int, Any, pd.DataFrame]]) -> pd.DataFrame:
    filas = []
    for k, modelo, _ in modelos:
        est = modelo.estimador
        if hasattr(est, "coef_"):
            vals, tipo = np.ravel(est.coef_), "coeficiente_estandarizado"
        elif hasattr(est, "booster_"):
            vals, tipo = est.booster_.feature_importance(importance_type="gain"), "ganancia"
        else:
            continue
        for c, v in zip(modelo.columnas, vals, strict=True):
            filas.append({"pliegue": k, "variable": c, "valor": float(v), "tipo": tipo})
    t = pd.DataFrame(filas)
    if t.empty:
        return t
    return t.groupby(["variable", "tipo"])["valor"].agg(media="mean", de="std").reset_index()


def signo_efecto(modelos: list[tuple[int, Any, pd.DataFrame]], col: str) -> float | None:
    from scipy.stats import spearmanr

    from src.modeling.escalera_modelos import matriz_escalon

    signos = []
    for _, modelo, val in modelos:
        if col not in modelo.columnas or val.empty:
            continue
        j = modelo.columnas.index(col)
        est = modelo.estimador
        if hasattr(est, "coef_"):
            signos.append(float(np.ravel(est.coef_)[j]))
        elif hasattr(est, "booster_"):
            X = matriz_escalon(modelo, val)
            contrib = est.booster_.predict(X, pred_contrib=True)[:, j]
            if np.ptp(X[:, j]) > 0 and np.ptp(contrib) > 0:
                signos.append(float(spearmanr(X[:, j], contrib).statistic))
    return float(np.mean(signos)) if signos else None


def sentido_fisiologico(
    perm: pd.DataFrame, modelos: list[tuple[int, Any, pd.DataFrame]]
) -> dict[str, Any]:
    cols_pat = [c for c in (modelos[0][1].columnas if modelos else []) if c.startswith("feat_pat_") and "media" in c]
    alertas = []
    detalle = {}
    for c in cols_pat:
        fila = perm[perm["variable"] == c] if not perm.empty else perm
        imp = float(fila["media"].iloc[0]) if len(fila) else None
        signo = signo_efecto(modelos, c)
        detalle[c] = {"importancia_permutacion": imp, "signo_efecto": signo}
        if imp is None or imp <= 0:
            alertas.append(f"{c}: importancia por permutación <= 0")
        if signo is not None and signo >= 0:
            alertas.append(f"{c}: efecto no negativo (se esperaba más PAT -> menos PAS)")
    if not cols_pat:
        alertas.append("el escalón no usa columnas de PAT (feat_pat_*_media_*)")
    return {"detalle": detalle, "alertas": alertas, "coherente": not alertas}


def figura_importancia(t: pd.DataFrame, ruta, titulo: str, top: int = 20):
    if t.empty:
        return None
    plt = plt_sin_pantalla()
    t = t.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(t))))
    ax.barh(t["variable"], t["media"], xerr=t["de"].fillna(0), color="#8172B2")
    ax.set_xlabel("Aumento del MAE por paciente al permutar (mmHg)")
    ax.set_title(titulo)
    ax.tick_params(axis="y", labelsize=7)
    return guardar_figura(fig, ruta)


def ejecutar(cfg: ConfigFase4, con_modelos: bool = True) -> dict[str, Any]:
    from src.evaluation.validez_clinica import prob_hta
    from src.evaluation.validez_tecnica import parametros_incertidumbre

    cfg.preparar()
    oof = cargar_oof(cfg)
    escalon, origen = escalon_seleccionado(cfg, oof, con_origen=True)
    oof_sel = oof[oof["escalon"] == escalon].reset_index(drop=True)
    test = cargar_test(cfg)
    sigma = parametros_incertidumbre(oof_sel, cfg.alfa)["sigma_residuos"]
    conjuntos: dict[str, pd.DataFrame] = {"dev": oof_sel}
    if test is not None and not test.empty:
        conjuntos["test"] = test
    figs = []
    out: dict[str, Any] = {
        "escalon": escalon,
        "origen_seleccion": origen,
        "sigma_residuos_oof": sigma,
        "test": "disponible" if "test" in conjuntos else "pendiente: corra --fase 3 --pasos cierre",
        "discriminacion": {},
        "calibracion": {},
    }

    for nombre, df in conjuntos.items():
        disc: dict[str, Any] = {}
        for u in cfg.umbrales_hta:
            disc[str(int(u))] = discriminacion(df, u, cfg.n_bootstrap, cfg.semilla, cfg.alfa_ic)
            curvas = roc_por_pliegue(df, u) if nombre == "dev" else []
            figs.append(figura_roc(df, u, curvas, cfg.figura_dir / f"roc_{int(u)}_{nombre}.png", nombre))
            figs.append(figura_pr(df, u, cfg.figura_dir / f"pr_{int(u)}_{nombre}.png", nombre))
        out["discriminacion"][nombre] = disc

        ag = agregar_por_paciente(df)
        cal = {
            "regresion_paciente": calibracion_regresion(ag["y"], ag["pred"]),
            "regresion_ventana": calibracion_regresion(df["y_true"], df["y_pred"]),
            "bland_altman_paciente": bland_altman(ag["y"], ag["pred"]),
            "bland_altman_ventana": bland_altman(df["y_true"], df["y_pred"]),
            "probabilidad": {},
        }
        figs.append(figura_calibracion_reg(cal["regresion_paciente"], cfg.figura_dir / f"calibracion_regresion_{nombre}.png", f"{nombre} (pacientes)"))
        figs.append(figura_bland_altman(ag["y"], ag["pred"], cal["bland_altman_paciente"], cfg.figura_dir / f"bland_altman_paciente_{nombre}.png", f"{nombre} pacientes"))
        figs.append(figura_bland_altman(df["y_true"], df["y_pred"], cal["bland_altman_ventana"], cfg.figura_dir / f"bland_altman_ventana_{nombre}.png", f"{nombre} ventanas"))
        for u in cfg.umbrales_hta:
            y_bin = (ag["y"] >= u).astype(int).to_numpy()
            conf = confiabilidad(prob_hta(ag["pred"].to_numpy(), u, sigma), y_bin)
            conf_v = confiabilidad(prob_hta(df["y_pred"].to_numpy(), u, sigma), (df["y_true"] >= u).astype(int).to_numpy())
            cal["probabilidad"][str(int(u))] = {"paciente": conf, "ventana": {k: v for k, v in conf_v.items() if k != "tabla"}}
            figs.append(figura_confiabilidad(conf, cfg.figura_dir / f"confiabilidad_{int(u)}_{nombre}.png", f"{nombre} · HTA ≥ {int(u)}"))
        out["calibracion"][nombre] = cal

    if con_modelos:
        try:
            abt = cargar_abt_fase4(cfg)
        except (FileNotFoundError, ValueError) as exc:
            out["aprendizaje"] = out["importancia"] = f"pendiente: {exc}"
        else:
            dev = abt[abt["split"].isin(["train", "val"])].reset_index(drop=True)
            target = cfg.fase3.target
            sem = semilla_escalera(cfg)
            curva = curva_aprendizaje(dev, oof_sel, escalon, target, sem)
            out["aprendizaje"] = diagnostico_aprendizaje(curva)
            if not curva.empty:
                figs.append(figura_aprendizaje(curva, cfg.figura_dir / f"aprendizaje_{escalon}.png", escalon))
            if escalon == "1_dummy":
                out["importancia"] = "no aplica: el escalón seleccionado es el dummy"
            else:
                modelos = modelos_por_pliegue(dev, oof_sel, escalon, target, sem)
                perm = importancia_permutacion(modelos, target, cfg.semilla)
                perm_fam = importancia_permutacion(modelos, target, cfg.semilla, por_familia=True)
                nat = importancia_nativa(modelos)
                out["importancia"] = {
                    "permutacion": perm.to_dict(orient="records"),
                    "permutacion_familia": perm_fam.to_dict(orient="records"),
                    "nativa": nat.to_dict(orient="records"),
                    "sentido_fisiologico": sentido_fisiologico(perm, modelos),
                }
                figs.append(figura_importancia(perm, cfg.figura_dir / "importancia_permutacion.png", "Permutación por pliegue"))
                figs.append(figura_importancia(perm_fam, cfg.figura_dir / "importancia_familia.png", "Permutación por familia"))
    out["figuras"] = [f.name for f in figs if f]
    return out


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso, sha256_archivo
    from src.evaluation.tablas_latex import tabla_discriminacion

    p = argparse.ArgumentParser(description="Fase 4 - Paso 3: curvas y tablas")
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--sin-modelos", action="store_true", help="omite aprendizaje e importancia")
    args = p.parse_args(argv)
    cfg = ConfigFase4() if args.n_bootstrap is None else ConfigFase4(n_bootstrap=args.n_bootstrap)
    try:
        res = ejecutar(cfg, con_modelos=not args.sin_modelos)
    except EntradaFaltanteError as exc:
        print(f"ERROR: {exc}")
        return 1
    ruta = guardar_json(cfg.out_dir / "curvas.json", res)
    tabla = tabla_discriminacion(cfg)
    auc = (res["discriminacion"]["dev"].get("140", {}).get("por_paciente", {}) or {}).get("auc", {})
    registrar_paso(
        cfg,
        "curvas",
        {"auc_140_paciente_dev": auc.get("est", float("nan"))},
        {"n_bootstrap": cfg.n_bootstrap, "escalon": res["escalon"]},
        [ruta, tabla, *[cfg.figura_dir / f for f in res["figuras"]]],
        hash_datos=sha256_archivo(cfg.oof),
    )
    print(f"[curvas] {ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
