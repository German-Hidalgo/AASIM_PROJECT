from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.config_fase4 import (
    ConfigFase4,
    EntradaFaltanteError,
    cargar_abt_fase4,
    cargar_json,
    cargar_oof,
    cargar_test,
    escalon_seleccionado,
    guardar_figura,
    guardar_json,
    modelos_por_pliegue,
    plt_sin_pantalla,
    semilla_escalera,
    unir_con_abt,
)
from src.evaluation.estadistica import bootstrap_por_paciente, ic_a_dict

DISPARIDAD_MAX: float = 1.25
IGUALDAD_OPORTUNIDAD_MAX: float = 0.10
MIN_POSITIVOS_SENSIBILIDAD: int = 10
SMD_UMBRAL: float = 0.2
N_GALERIA: int = 12
BINS_EDAD = [-np.inf, 40, 60, 75, np.inf]
ETIQUETAS_EDAD = ["<40", "40-60", "60-75", ">=75"]


def marcar_criticos(df: pd.DataFrame, umbral_mmhg: float = 15.0) -> pd.Series:
    y, p = df["y_true"], df["y_pred"]
    cruce = ((y >= 140) & (p < 120)) | ((y < 120) & (p >= 140))
    return ((p - y).abs() > umbral_mmhg) | cruce


def tasas_criticas(df: pd.DataFrame, umbral: float, n_boot: int, semilla: int) -> dict[str, Any]:
    def _f(d: pd.DataFrame) -> dict[str, float]:
        c = marcar_criticos(d, umbral)
        return {
            "tasa_ventana": float(c.mean()),
            "tasa_paciente": float(c.groupby(d["subject_id"]).mean().mean()),
            "frac_pacientes_con_alguno": float(c.groupby(d["subject_id"]).any().mean()),
        }

    return ic_a_dict(bootstrap_por_paciente(df, _f, n=n_boot, semilla=semilla))


def error_vs_pas(df: pd.DataFrame, ancho: float = 10.0) -> list[dict[str, float]]:
    d = df.assign(err=df["y_pred"] - df["y_true"])
    d["bin"] = (np.floor(d["y_true"] / ancho) * ancho).astype(int)
    t = d.groupby("bin").agg(error_medio=("err", "mean"), n=("err", "size"), n_pacientes=("subject_id", "nunique"))
    return t.reset_index().rename(columns={"bin": "pas_real_desde"}).to_dict(orient="records")


def smd(a: pd.Series, b: pd.Series) -> float:
    a, b = pd.to_numeric(a, errors="coerce").dropna(), pd.to_numeric(b, errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else float("nan")


def perfil_criticos(df: pd.DataFrame, criticos: pd.Series) -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith("feat_")] + [
        c for c in ("bsqi", "ksqi", "psqi", "ssqi", "sqi_composite", "age") if c in df.columns
    ]
    filas = [{"variable": c, "smd": smd(df.loc[criticos, c], df.loc[~criticos, c])} for c in cols]
    for col, valor in (("source", "VitalDB"), ("biological_sex", "F")):
        if col in df.columns:
            filas.append(
                {"variable": f"{col}=={valor}", "smd": smd((df.loc[criticos, col] == valor).astype(float), (df.loc[~criticos, col] == valor).astype(float))}
            )
    t = pd.DataFrame(filas).dropna()
    if t.empty:
        return t
    t["marcada"] = t["smd"].abs() > SMD_UMBRAL
    return t.sort_values("smd", key=np.abs, ascending=False)


def contribuciones(modelo: Any, df: pd.DataFrame) -> pd.DataFrame:
    from src.modeling.escalera_modelos import matriz_escalon

    X = matriz_escalon(modelo, df)
    est = modelo.estimador
    if hasattr(est, "coef_"):
        c = X * np.ravel(est.coef_)[None, :]
    elif hasattr(est, "booster_"):
        c = est.booster_.predict(X, pred_contrib=True)[:, :-1]
    else:
        c = np.zeros_like(X)
    return pd.DataFrame(c, columns=modelo.columnas, index=df.index)


def top_contribuciones(contrib: pd.DataFrame, errores: pd.Series, k: int = 3) -> list[list[str]]:
    out = []
    for i, fila in contrib.iterrows():
        signo = np.sign(errores.loc[i]) or 1.0
        out.append(list((fila * signo).sort_values(ascending=False).head(k).index))
    return out


def explicacion_local(
    modelos: list[tuple[int, Any, pd.DataFrame]],
    oof_crit: pd.DataFrame,
    target: str,
) -> dict[str, Any]:
    from collections import Counter

    conteo: Counter[str] = Counter()
    ejemplos = []
    for k, modelo, val in modelos:
        crit_k = oof_crit[oof_crit["pliegue"] == k]
        if crit_k.empty:
            continue
        filas = val.merge(crit_k[["subject_id", "win_index", "y_pred"]], on=["subject_id", "win_index"])
        if filas.empty:
            continue
        contrib = contribuciones(modelo, filas)
        errores = filas["y_pred"] - filas[target]
        tops = top_contribuciones(contrib, errores)
        for t in tops:
            conteo.update(t)
        for (_, f), t in zip(filas.head(20).iterrows(), tops[:20], strict=False):
            ejemplos.append(
                {"subject_id": f["subject_id"], "win_index": int(f["win_index"]), "error": float(f["y_pred"] - f[target]), "top3": t}
            )
    total = sum(conteo.values()) or 1
    return {
        "frecuencia_top3": [{"variable": v, "veces": n, "frac": n / total} for v, n in conteo.most_common(20)],
        "ejemplos": ejemplos[:20],
    }


def tabla_pacientes(df: pd.DataFrame, q: float | None) -> pd.DataFrame:
    d = df.assign(err=df["y_pred"] - df["y_true"])
    if q is not None:
        d["cubierta"] = d["err"].abs() <= q
    agg: dict[str, tuple[str, str]] = {
        "mae": ("err", lambda e: float(np.abs(e).mean())),  # type: ignore[dict-item]
        "sesgo": ("err", "mean"),
        "y": ("y_true", "mean"),
        "pred": ("y_pred", "mean"),
    }
    if q is not None:
        agg["cobertura"] = ("cubierta", "mean")
    for c in ("source", "biological_sex", "age"):
        if c in d.columns:
            agg[c] = (c, "first")
    p = d.groupby("subject_id").agg(**agg)
    if "age" in p.columns:
        p["edad"] = pd.cut(p["age"], BINS_EDAD, labels=ETIQUETAS_EDAD, right=False).astype(str)
    p["estrato_pas"] = pd.cut(p["y"], [-np.inf, 120, 140, np.inf], labels=["<120", "120-140", ">=140"], right=False).astype(str)
    p["estado_hta"] = np.where(p["y"] >= 140, "HTA", "no HTA")
    if "source" in p.columns:
        p["fuente"] = p["source"].map({"MIMIC": "MIMIC (UCI)", "VitalDB": "VitalDB (quirófano)"}).fillna(p["source"])
    if "biological_sex" in p.columns:
        p["sexo"] = p["biological_sex"]
    return p


def equidad(
    df: pd.DataFrame,
    q: float | None,
    corte: float | None,
    umbral_hta: float,
    min_pac: int,
    n_boot: int,
    semilla: int,
) -> dict[str, Any]:
    p = tabla_pacientes(df, q)
    out: dict[str, Any] = {"subgrupos": {}, "criterios": {}}
    for var in ("sexo", "edad", "fuente", "estrato_pas", "estado_hta"):
        if var not in p.columns:
            continue
        grupos = {}
        for g, sub in p.groupby(var):
            n = len(sub)
            fila: dict[str, Any] = {"n_pacientes": int(n), "estado": "ok" if n >= min_pac else "insuficiente"}
            fila["mae"] = float(sub["mae"].mean())
            fila["sesgo"] = float(sub["sesgo"].mean())
            if "cobertura" in sub.columns:
                fila["cobertura"] = float(sub["cobertura"].mean())
            if corte is not None:
                pos, pred_pos = sub["y"] >= umbral_hta, sub["pred"] >= corte
                fila["n_hta"] = int(pos.sum())
                fila["sensibilidad"] = (
                    float((pos & pred_pos).sum() / pos.sum())
                    if pos.sum() >= MIN_POSITIVOS_SENSIBILIDAD
                    else None
                )
                fila["especificidad"] = float((~pos & ~pred_pos).sum() / (~pos).sum()) if (~pos).sum() else None
            if n >= min_pac and n_boot > 0:
                sids = set(sub.index)
                d_sub = df[df["subject_id"].isin(sids)]
                ic = bootstrap_por_paciente(
                    d_sub,
                    lambda d: {"mae": float((d["y_pred"] - d["y_true"]).abs().groupby(d["subject_id"]).mean().mean())},
                    n=n_boot,
                    semilla=semilla,
                )
                fila["mae_ic"] = ic_a_dict(ic)["mae"]
            grupos[str(g)] = fila
        out["subgrupos"][var] = grupos
        validos = {g: f for g, f in grupos.items() if f["estado"] == "ok"}
        crit: dict[str, Any] = {"n_grupos_validos": len(validos)}
        maes = [f["mae"] for f in validos.values() if f["mae"] > 0]
        if len(maes) >= 2:
            crit["cociente_disparidad"] = float(max(maes) / min(maes))
            crit["cumple_disparidad"] = bool(crit["cociente_disparidad"] <= DISPARIDAD_MAX)
        sens = [f["sensibilidad"] for f in validos.values() if f.get("sensibilidad") is not None]
        if len(sens) >= 2:
            crit["diferencia_igualdad_oportunidad"] = float(max(sens) - min(sens))
            crit["cumple_igualdad_oportunidad"] = bool(crit["diferencia_igualdad_oportunidad"] <= IGUALDAD_OPORTUNIDAD_MAX)
        crit["entra_en_criterio"] = var not in ("estrato_pas", "estado_hta")
        out["criterios"][var] = crit
    demograficos = [c for v, c in out["criterios"].items() if c["entra_en_criterio"]]
    disp = [c["cociente_disparidad"] for c in demograficos if "cociente_disparidad" in c]
    io = [c["diferencia_igualdad_oportunidad"] for c in demograficos if "diferencia_igualdad_oportunidad" in c]
    out["resumen"] = {
        "max_cociente_disparidad": max(disp) if disp else None,
        "max_diferencia_igualdad_oportunidad": max(io) if io else None,
        "cumple_disparidad": all(d <= DISPARIDAD_MAX for d in disp) if disp else None,
        "cumple_igualdad_oportunidad": all(d <= IGUALDAD_OPORTUNIDAD_MAX for d in io) if io else None,
        "nota_estrato_pas": "La disparidad por nivel de PAS es esperable en regresión; se informa aparte.",
    }
    return out


def figura_error_vs_pas(df: pd.DataFrame, tabla: list[dict[str, float]], ruta: Path, titulo: str):
    plt = plt_sin_pantalla()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(df["y_true"], df["y_pred"] - df["y_true"], s=5, alpha=0.3)
    t = pd.DataFrame(tabla)
    if not t.empty:
        ax.plot(t["pas_real_desde"] + 5, t["error_medio"], "o-", color="C3", label="Media por bin de 10 mmHg")
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("PAS real (mmHg)")
    ax.set_ylabel("Predicha - real (mmHg)")
    ax.set_title(f"Error vs PAS real · {titulo}")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def figura_smd(t: pd.DataFrame, ruta: Path, top: int = 20):
    if t.empty:
        return None
    plt = plt_sin_pantalla()
    t = t.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(t))))
    ax.barh(t["variable"], t["smd"], color=np.where(t["marcada"], "#C44E52", "#8C8C8C"))
    for x in (-SMD_UMBRAL, SMD_UMBRAL):
        ax.axvline(x, ls="--", color="gray", lw=1)
    ax.set_xlabel("SMD (críticas - no críticas)")
    ax.set_title("Perfil de las ventanas con error crítico")
    ax.tick_params(axis="y", labelsize=7)
    return guardar_figura(fig, ruta)


def figura_equidad(eq: dict[str, Any], ruta: Path, titulo: str):
    plt = plt_sin_pantalla()
    etiquetas, maes, colores = [], [], []
    for var, grupos in eq["subgrupos"].items():
        for g, f in grupos.items():
            etiquetas.append(f"{var}={g}\n(n={f['n_pacientes']})")
            maes.append(f["mae"])
            colores.append("#4C72B0" if f["estado"] == "ok" else "#CCCCCC")
    if not maes:
        return None
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(maes)), 4))
    ax.bar(range(len(maes)), maes, color=colores)
    ax.set_xticks(range(len(maes)), etiquetas, fontsize=6, rotation=45, ha="right")
    ax.set_ylabel("MAE por paciente (mmHg)")
    ax.set_title(f"Equidad por subgrupo · {titulo} (gris: < 20 pacientes)")
    return guardar_figura(fig, ruta)


def figura_galeria(peores: pd.DataFrame, splits_dir: Path, ruta: Path) -> Path | None:
    from src.features.signal_features import detectar_picos_ppg, filtrar_ppg
    from src.preprocessing.filters import FilterConfig, apply_filter_chain
    from src.sqi.quality_assessment import pan_tompkins_detector

    paneles = []
    for _, f in peores.iterrows():
        ruta_npz = Path(splits_dir) / "val" / str(f["subject_id"]) / "senales.npz"
        if not ruta_npz.is_file():
            continue
        with np.load(ruta_npz, allow_pickle=False) as z:
            idx = np.flatnonzero(z["win_index"] == int(f["win_index"]))
            if idx.size == 0:
                continue
            paneles.append((f, z["ecg"][idx[0]].astype(float), z["ppg"][idx[0]].astype(float)))
    if not paneles:
        return None
    plt = plt_sin_pantalla()
    fs = 125.0
    fig, axes = plt.subplots(len(paneles), 1, figsize=(10, 1.6 * len(paneles)), squeeze=False)
    for ax, (f, ecg, ppg) in zip(axes[:, 0], paneles, strict=True):
        t = np.arange(ecg.size) / fs
        e = apply_filter_chain(ecg, FilterConfig(fs)).signal
        r = pan_tompkins_detector(e, fs)
        ax.plot(t, e, lw=0.6, color="C0")
        ax.plot(t[r], e[r], "rv", ms=3)
        if np.all(np.isfinite(ppg)):
            pf = filtrar_ppg(ppg, fs)
            pk = detectar_picos_ppg(pf, fs)
            ax2 = ax.twinx()
            ax2.plot(t, pf, lw=0.6, color="C2")
            ax2.plot(t[pk], pf[pk], "k^", ms=3)
            ax2.set_yticks([])
        ax.set_yticks([])
        ax.set_title(
            f"{f['subject_id']} · ventana {int(f['win_index'])} · real {f['y_true']:.0f} / "
            f"pred {f['y_pred']:.0f} mmHg",
            fontsize=7,
        )
    axes[-1, 0].set_xlabel("Tiempo (s)")
    return guardar_figura(fig, ruta)


def _corte_congelado(cfg: ConfigFase4, oof_sel: pd.DataFrame, umbral: float) -> float | None:
    from src.evaluation.validez_clinica import CRITERIO_OPERATIVO, cortes_por_umbral, leer_costos

    clin = cargar_json(cfg.out_dir / "validez_clinica.json") or {}
    cortes = clin.get("cortes_congelados") or cortes_por_umbral(oof_sel, (umbral,), leer_costos(cfg.costos))
    return (cortes.get(str(int(umbral))) or {}).get(CRITERIO_OPERATIVO)


def ejecutar(cfg: ConfigFase4, con_modelos: bool = True) -> dict[str, Any]:
    from src.evaluation.validez_tecnica import parametros_incertidumbre

    cfg.preparar()
    oof = cargar_oof(cfg)
    escalon, origen = escalon_seleccionado(cfg, oof, con_origen=True)
    oof_sel = oof[oof["escalon"] == escalon].reset_index(drop=True)
    test = cargar_test(cfg)
    tec = cargar_json(cfg.out_dir / "validez_tecnica.json") or {}
    q = (tec.get("parametros_inferencia") or parametros_incertidumbre(oof_sel, cfg.alfa))["q_90"]
    u = cfg.umbrales_hta[0]
    corte = _corte_congelado(cfg, oof_sel, u)

    conjuntos = {"dev": oof_sel}
    if test is not None and not test.empty:
        conjuntos["test"] = test
    out: dict[str, Any] = {
        "escalon": escalon,
        "origen_seleccion": origen,
        "definicion_critico": f"|error| > {cfg.error_critico_mmhg} mmHg o cruce >=140 vs <120",
        "q_90": q,
        "corte_operativo_140": corte,
        "test": "disponible" if "test" in conjuntos else "pendiente: corra --fase 3 --pasos cierre",
        "criticos": {},
        "equidad": {},
    }
    figs = []
    for nombre, df in conjuntos.items():
        out["criticos"][nombre] = {
            "tasas": tasas_criticas(df, cfg.error_critico_mmhg, cfg.n_bootstrap, cfg.semilla),
            "error_vs_pas": error_vs_pas(df),
        }
        figs.append(figura_error_vs_pas(df, out["criticos"][nombre]["error_vs_pas"], cfg.figura_dir / f"error_vs_pas_{nombre}.png", nombre))
        eq = equidad(df, q, corte, u, cfg.min_pacientes_subgrupo, cfg.n_bootstrap, cfg.semilla)
        out["equidad"][nombre] = eq
        figs.append(figura_equidad(eq, cfg.figura_dir / f"equidad_{nombre}.png", nombre))

    if con_modelos:
        try:
            abt = cargar_abt_fase4(cfg)
        except (FileNotFoundError, ValueError) as exc:
            out["perfil_criticos"] = out["explicacion_local"] = f"pendiente: {exc}"
        else:
            dev = abt[abt["split"].isin(["train", "val"])].reset_index(drop=True)
            oof_feat = unir_con_abt(oof_sel, abt)
            crit = marcar_criticos(oof_feat, cfg.error_critico_mmhg)
            perfil = perfil_criticos(oof_feat, crit)
            out["perfil_criticos"] = perfil.to_dict(orient="records")
            figs.append(figura_smd(perfil, cfg.figura_dir / "smd_criticos.png"))
            if escalon != "1_dummy":
                modelos = modelos_por_pliegue(dev, oof_sel, escalon, cfg.fase3.target, semilla_escalera(cfg))
                out["explicacion_local"] = explicacion_local(modelos, oof_sel[crit.to_numpy()], cfg.fase3.target)
            val = oof_sel[oof_sel["split"] == "val"]
            peores = val.assign(ae=(val["y_pred"] - val["y_true"]).abs()).nlargest(N_GALERIA, "ae")
            g = figura_galeria(peores, cfg.splits_dir, cfg.figura_dir / "galeria_val.png")
            if g:
                figs.append(g)
            out["galeria_val"] = (
                peores[["subject_id", "win_index", "y_true", "y_pred"]].to_dict(orient="records")
                if g
                else "pendiente: no hay senales.npz de val en data/splits"
            )
    out["figuras"] = [f.name for f in figs if f]
    return out


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso, sha256_archivo
    from src.evaluation.tablas_latex import tabla_equidad

    p = argparse.ArgumentParser(description="Fase 4 - Paso 7: explicabilidad y equidad")
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--sin-modelos", action="store_true")
    args = p.parse_args(argv)
    cfg = ConfigFase4() if args.n_bootstrap is None else ConfigFase4(n_bootstrap=args.n_bootstrap)
    try:
        res = ejecutar(cfg, con_modelos=not args.sin_modelos)
    except EntradaFaltanteError as exc:
        print(f"ERROR: {exc}")
        return 1
    ruta = guardar_json(cfg.out_dir / "explicabilidad.json", res)
    tabla = tabla_equidad(cfg)
    registrar_paso(
        cfg,
        "explicabilidad",
        {"equidad_dev": res["equidad"]["dev"]["resumen"]},
        {"umbral_critico": cfg.error_critico_mmhg, "min_pacientes": cfg.min_pacientes_subgrupo},
        [ruta, tabla, *[cfg.figura_dir / f for f in res["figuras"]]],
        hash_datos=sha256_archivo(cfg.oof),
    )
    print(f"[explicabilidad] {ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
