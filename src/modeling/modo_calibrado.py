from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import SEMILLA_DEFAULT, ConfigFase3
from src.modeling.validation import metricas_regresion


PREFIJO_DEMO_DELTA = "delta_feat_demo_"


def columnas_delta(ev: pd.DataFrame, con_pat: bool = True) -> list[str]:
    cols = sorted(
        c for c in ev.columns
        if c.startswith("delta_feat_") and not c.startswith(PREFIJO_DEMO_DELTA)
    )
    return cols if con_pat else [c for c in cols if not c.startswith("delta_feat_pat_")]


def preparar_datos_calibrados(
    abt: pd.DataFrame,
    target: str = "sbp_mmhg",
    k_calibracion: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols_feat = sorted(c for c in abt.columns if c.startswith("feat_"))
    calib_filas = []
    eval_filas = []

    if "win_index" in abt.columns:
        abt = abt.sort_values(["subject_id", "win_index"])
    for sid, grp in abt.groupby("subject_id", sort=False):
        if len(grp) <= k_calibracion:
            continue
        v_calib = grp.iloc[:k_calibracion]
        v_eval = grp.iloc[k_calibracion:].copy()

        base_target = float(v_calib[target].mean())
        base_feats = v_calib[cols_feat].mean()

        calib_filas.append(v_calib)

        v_eval["target_base"] = base_target
        v_eval["target_real"] = v_eval[target]
        v_eval["delta_target"] = v_eval[target] - base_target
        v_eval["distancia_calibracion"] = np.arange(1, len(v_eval) + 1)

        for c in cols_feat:
            v_eval[f"delta_{c}"] = v_eval[c] - base_feats[c]

        eval_filas.append(v_eval)

    df_calib = pd.concat(calib_filas, ignore_index=True) if calib_filas else pd.DataFrame()
    df_eval = pd.concat(eval_filas, ignore_index=True) if eval_filas else pd.DataFrame()
    return df_calib, df_eval


def evaluar_modo_calibrado(
    abt: pd.DataFrame,
    target: str = "sbp_mmhg",
    k_calibracion: int = 3,
    semilla: int = SEMILLA_DEFAULT,
) -> dict[str, Any]:
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import Ridge

    from src.modeling.pipeline import ajustar, construir_pipeline, transformar

    df_calib, df_eval = preparar_datos_calibrados(abt, target=target, k_calibracion=k_calibracion)
    if df_eval.empty:
        raise ValueError("No hay suficientes ventanas para evaluar el modo calibrado.")

    train_eval = df_eval[df_eval["split"] == "train"].copy()
    val_eval = df_eval[df_eval["split"] == "val"].copy()

    if val_eval.empty:
        sids = sorted(train_eval["subject_id"].unique())
        rng = np.random.RandomState(semilla)
        rng.shuffle(sids)
        n_val = max(1, int(0.20 * len(sids)))
        val_eval = train_eval[train_eval["subject_id"].isin(sids[:n_val])].copy()
        train_eval = train_eval[train_eval["subject_id"].isin(sids[n_val:])].copy()

    delta_cols = columnas_delta(df_eval, True)

    pipe = ajustar(construir_pipeline(tuple(delta_cols)), train_eval[delta_cols])
    Xtr = transformar(pipe, train_eval[delta_cols]).to_numpy(dtype=float)
    Xva = transformar(pipe, val_eval[delta_cols]).to_numpy(dtype=float)

    ytr_delta = train_eval["delta_target"].to_numpy(dtype=float)
    yva_delta = val_eval["delta_target"].to_numpy(dtype=float)

    resultados: dict[str, Any] = {}

    dum = DummyRegressor(strategy="mean")
    dum.fit(Xtr, ytr_delta)
    pred_delta_dum = dum.predict(Xva)
    pred_pas_dum = val_eval["target_base"].to_numpy(dtype=float) + pred_delta_dum
    m_dum = metricas_regresion(val_eval["target_real"].to_numpy(dtype=float), pred_pas_dum)
    resultados["dummy_calibrado"] = {
        "mae_pas": float(m_dum["mae"]),
        "rmse_pas": float(m_dum["rmse"]),
        "mae_delta": float(np.mean(np.abs(yva_delta - pred_delta_dum))),
    }

    ridge = Ridge(alpha=10.0, random_state=semilla)
    ridge.fit(Xtr, ytr_delta)
    pred_delta_ridge = ridge.predict(Xva)
    pred_pas_ridge = val_eval["target_base"].to_numpy(dtype=float) + pred_delta_ridge
    m_ridge = metricas_regresion(val_eval["target_real"].to_numpy(dtype=float), pred_pas_ridge)
    resultados["ridge_calibrado"] = {
        "mae_pas": float(m_ridge["mae"]),
        "rmse_pas": float(m_ridge["rmse"]),
        "mae_delta": float(np.mean(np.abs(yva_delta - pred_delta_ridge))),
        "mejora_vs_dummy_pct": float(
            100.0 * (m_dum["mae"] - m_ridge["mae"]) / m_dum["mae"]
        ),
    }

    err_ridge = np.abs(val_eval["target_real"].to_numpy(dtype=float) - pred_pas_ridge)
    err_dum = np.abs(val_eval["target_real"].to_numpy(dtype=float) - pred_pas_dum)
    dist = val_eval["distancia_calibracion"].to_numpy()
    error_por_distancia = [
        {
            "distancia": int(d),
            "n_ventanas": int((dist == d).sum()),
            "mae_ridge": float(err_ridge[dist == d].mean()),
            "mae_dummy": float(err_dum[dist == d].mean()),
        }
        for d in np.unique(dist)
    ]

    resumen = {
        "k_ventanas_calibracion": k_calibracion,
        "error_por_distancia": error_por_distancia,
        "n_pacientes_evaluados": len(val_eval["subject_id"].unique()),
        "n_ventanas_evaluadas": len(val_eval),
        "variacion_intra_paciente_sd_mmhg": float(df_eval["delta_target"].std()),
        "modelos": resultados,
    }
    return resumen


ALFA_RIDGE_CALIBRADO: float = 100.0
UMBRAL_HTA: float = 140.0
AAMI_ME_MAX: float = 5.0
AAMI_SD_MAX: float = 8.0
REFERENCIA_V110: dict[str, dict[str, float]] = {
    "ridge_calibrado": {"mae": 13.52, "auc_ventana": 0.848, "auc_paciente": 0.886},
    "solo_calibracion": {"mae": 14.61, "auc_ventana": 0.800, "auc_paciente": 0.825},
}
OUT_V2 = Path(__file__).resolve().parents[2] / "results" / "modeling" / "fase3_v2" / "calibrado"


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def metricas_calibrado(
    ev: pd.DataFrame, pred_pas: np.ndarray, umbral: float = UMBRAL_HTA
) -> dict[str, Any]:
    real = ev["target_real"].to_numpy(dtype=float)
    pred = np.asarray(pred_pas, dtype=float)
    err = pred - real
    me = float(np.mean(err))
    sd = float(np.std(err, ddof=1)) if err.size > 1 else float("nan")
    y_v = (real >= umbral).astype(int)
    pac = pd.DataFrame(
        {"s": ev["subject_id"].astype(str).to_numpy(), "y": y_v, "p": pred}
    ).groupby("s").mean()
    y_p = (pac["y"] >= 0.5).astype(int).to_numpy()
    return {
        "mae": float(np.mean(np.abs(err))),
        "mae_paciente": float(
            pd.Series(np.abs(err)).groupby(ev["subject_id"].astype(str).to_numpy()).mean().mean()
        ),
        "me": me,
        "sd": sd,
        "aami_cumple": bool(abs(me) <= AAMI_ME_MAX and sd <= AAMI_SD_MAX),
        "auc_ventana": _auc(y_v, pred),
        "auc_paciente": _auc(y_p, pac["p"].to_numpy()),
    }


def ajustar_modelo_calibrado(
    tipo: str,
    tr: pd.DataFrame,
    cols: list[str],
    semilla: int,
) -> tuple[Any, Any]:
    from src.modeling.escalera_modelos import (
        PACIENCIA_LGBM,
        PARAMS_LGBM,
        _separar_early_stop,
    )
    from src.modeling.pipeline import ajustar, construir_pipeline, transformar
    from src.modeling.validacion_cruzada import pesos_por_paciente

    y = tr["delta_target"].to_numpy(dtype=float)
    sujetos = tr["subject_id"].astype(str).to_numpy()
    if tipo == "ridge":
        from sklearn.linear_model import Ridge

        pipe = ajustar(construir_pipeline(tuple(cols)), tr[cols])
        modelo = Ridge(alpha=ALFA_RIDGE_CALIBRADO, random_state=semilla)
        modelo.fit(
            transformar(pipe, tr[cols]).to_numpy(dtype=float), y,
            sample_weight=pesos_por_paciente(sujetos),
        )
        return pipe, modelo
    if tipo == "lightgbm":
        import lightgbm
        from lightgbm import LGBMRegressor

        m_fit, m_es = _separar_early_stop(sujetos, semilla)
        pipe = ajustar(construir_pipeline(tuple(cols)), tr.loc[m_fit, cols])
        modelo = LGBMRegressor(**PARAMS_LGBM, random_state=semilla)
        kw: dict[str, Any] = {"sample_weight": pesos_por_paciente(sujetos[m_fit])}
        if m_es.any():
            kw.update(
                eval_set=[(transformar(pipe, tr.loc[m_es, cols]).to_numpy(dtype=float),
                           y[m_es])],
                eval_sample_weight=[pesos_por_paciente(sujetos[m_es])],
                callbacks=[lightgbm.early_stopping(PACIENCIA_LGBM, verbose=False),
                           lightgbm.log_evaluation(0)],
            )
        modelo.fit(transformar(pipe, tr.loc[m_fit, cols]).to_numpy(dtype=float), y[m_fit], **kw)
        return pipe, modelo
    raise ValueError(f"tipo desconocido: {tipo!r}")


def _ajustar_predecir(
    tipo: str,
    tr: pd.DataFrame,
    va: pd.DataFrame,
    cols: list[str],
    semilla: int,
) -> np.ndarray:
    from src.modeling.pipeline import transformar

    pipe, modelo = ajustar_modelo_calibrado(tipo, tr, cols, semilla)
    return modelo.predict(transformar(pipe, va[cols]).to_numpy(dtype=float))


def evaluar_calibrado_v2(
    abt: pd.DataFrame,
    target: str = "sbp_mmhg",
    k_calibracion: int = 3,
    semilla: int = SEMILLA_DEFAULT,
    split_eval: str = "val",
) -> dict[str, Any]:
    _, ev = preparar_datos_calibrados(abt, target=target, k_calibracion=k_calibracion)
    if ev.empty:
        raise ValueError("No hay suficientes ventanas para evaluar el modo calibrado.")
    tr = ev[ev["split"] == "train"].reset_index(drop=True)
    va = ev[ev["split"] == split_eval].reset_index(drop=True)
    if tr.empty or va.empty:
        raise ValueError(f"Faltan ventanas de train o de {split_eval!r} tras calibrar.")

    delta_todas = columnas_delta(ev, True)
    delta_sin_pat = columnas_delta(ev, False)
    base = va["target_base"].to_numpy(dtype=float)
    delta_media = float(tr["delta_target"].mean())

    preds: dict[str, np.ndarray] = {
        "solo_calibracion": base.copy(),
        "dummy_calibrado": base + delta_media,
    }
    variantes = {"con_pat": delta_todas, "sin_pat": delta_sin_pat}
    for tipo in ("ridge", "lightgbm"):
        if tipo == "lightgbm":
            try:
                import lightgbm  # noqa: F401
            except ImportError:
                continue
        for nombre_var, cols in variantes.items():
            if not cols:
                continue
            preds[f"{tipo}_calibrado_{nombre_var}"] = base + _ajustar_predecir(
                tipo, tr, va, cols, semilla
            )

    modelos = {nombre: metricas_calibrado(va, p) for nombre, p in preds.items()}
    for nombre, m in modelos.items():
        m["mejora_mae_vs_solo_calibracion_pct"] = float(
            100.0 * (modelos["solo_calibracion"]["mae"] - m["mae"])
            / modelos["solo_calibracion"]["mae"]
        )
    ablacion = {
        tipo: {
            "mae_con_pat": modelos[f"{tipo}_calibrado_con_pat"]["mae"],
            "mae_sin_pat": modelos[f"{tipo}_calibrado_sin_pat"]["mae"],
            "aporte_pat_mmhg": modelos[f"{tipo}_calibrado_sin_pat"]["mae"]
            - modelos[f"{tipo}_calibrado_con_pat"]["mae"],
            "auc_paciente_con_pat": modelos[f"{tipo}_calibrado_con_pat"]["auc_paciente"],
            "auc_paciente_sin_pat": modelos[f"{tipo}_calibrado_sin_pat"]["auc_paciente"],
        }
        for tipo in ("ridge", "lightgbm")
        if f"{tipo}_calibrado_con_pat" in modelos and f"{tipo}_calibrado_sin_pat" in modelos
    }

    real = va["target_real"].to_numpy(dtype=float)
    dist = va["distancia_calibracion"].to_numpy()
    error_por_distancia = [
        {
            "distancia": int(d),
            "n_ventanas": int((dist == d).sum()),
            **{f"mae_{n}": float(np.abs(p - real)[dist == d].mean()) for n, p in preds.items()},
        }
        for d in np.unique(dist)
    ]

    return {
        "version": "v2",
        "split_eval": split_eval,
        "k_ventanas_calibracion": k_calibracion,
        "n_pacientes_train": int(tr["subject_id"].nunique()),
        "n_ventanas_train": len(tr),
        "n_pacientes_evaluados": int(va["subject_id"].nunique()),
        "n_ventanas_evaluadas": len(va),
        "variacion_intra_paciente_sd_mmhg": float(ev["delta_target"].std()),
        "delta_pat_pie_presente": "delta_feat_pat_pie_media_ms" in delta_todas,
        "columnas_delta_pat": [c for c in delta_todas if c.startswith("delta_feat_pat_")],
        "n_columnas_delta": {"con_pat": len(delta_todas), "sin_pat": len(delta_sin_pat)},
        "alfa_ridge": ALFA_RIDGE_CALIBRADO,
        "modelos": modelos,
        "ablacion_pat": ablacion,
        "error_por_distancia": error_por_distancia,
        "referencia_v110": REFERENCIA_V110,
    }


def tabla_calibrado_md(res: dict[str, Any], antes: dict[str, Any] | None = None) -> str:
    def f(v: Any, nd: int = 2) -> str:
        return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"

    cab = "| Modelo | MAE | ME ± DE | AAMI | AUC ventana | AUC paciente |"
    sep = "|---|---|---|---|---|---|"
    if antes:
        cab += " MAE v1.1.0 | AUC pac. v1.1.0 |"
        sep += "---|---|"
    lineas = [cab, sep]
    for nombre, m in res["modelos"].items():
        fila = (
            f"| {nombre} | {f(m['mae'])} | {f(m['me'])} ± {f(m['sd'])} | "
            f"{'sí' if m['aami_cumple'] else 'no'} | {f(m['auc_ventana'], 3)} | "
            f"{f(m['auc_paciente'], 3)} |"
        )
        if antes:
            a = antes.get("modelos", {}).get(nombre, {})
            fila += f" {f(a.get('mae'))} | {f(a.get('auc_paciente'), 3)} |"
        lineas.append(fila)
    return "\n".join(lineas)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FASE 3 - Modo calibrado v2 (Delta-PAS).")
    p.add_argument("--abt-dir", type=Path, default=None)
    p.add_argument(
        "--abt-version", type=str, default=None,
        help="versión de la ABT (p. ej. 1.1.0); por defecto la vigente",
    )
    p.add_argument("--k-calibracion", type=int, default=3)
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument("--out", type=Path, default=OUT_V2)
    p.add_argument(
        "--antes", type=Path, default=None,
        help="resumen v2 calculado sobre la ABT v1.1.0, para la tabla antes/después",
    )
    args = p.parse_args(argv)

    from src.modeling.abt import cargar_abt

    cfg = ConfigFase3(semilla=args.semilla, abt_dir=args.abt_dir or ConfigFase3().abt_dir)
    abt = cargar_abt(cfg.abt_dir, version=args.abt_version)
    salida = evaluar_calibrado_v2(
        abt, target=cfg.target, k_calibracion=args.k_calibracion, semilla=args.semilla
    )
    salida["abt_version"] = args.abt_version or "vigente"

    sufijo = f"_v{args.abt_version}" if args.abt_version else ""
    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / f"resumen_calibrado{sufijo}.json"
    out_json.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    antes = (
        json.loads(args.antes.read_text(encoding="utf-8"))
        if args.antes and args.antes.exists()
        else None
    )
    md = [
        f"# Modo calibrado v2 (ABT {salida['abt_version']}, k = {args.k_calibracion})",
        "",
        f"Evaluación en {salida['split_eval']}: {salida['n_pacientes_evaluados']} pacientes, "
        f"{salida['n_ventanas_evaluadas']} ventanas. delta_feat_pat_pie_media_ms presente: "
        f"{salida['delta_pat_pie_presente']}.",
        "",
        tabla_calibrado_md(salida, antes),
        "",
        "Referencia v1.1.0 (Ridge calibrado, alpha = 100): MAE 13.52 mmHg, AUC ventana "
        "0.848, AUC paciente 0.886.",
    ]
    (args.out / f"resumen_calibrado{sufijo}.md").write_text("\n".join(md) + "\n",
                                                           encoding="utf-8")
    print(json.dumps(salida, indent=2, ensure_ascii=False))
    print(f"[calibrado] Resultados guardados en {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
