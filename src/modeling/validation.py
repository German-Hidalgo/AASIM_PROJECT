from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.baselines import SEMILLA_DEFAULT

from src.partitioning.split_dataset import subject_group_kfold


def metricas_regresion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    validos = np.isfinite(y_true) & np.isfinite(y_pred)
    if not validos.all():
        y_true, y_pred = y_true[validos], y_pred[validos]
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    me = float(np.mean(err))
    sd = float(np.std(err, ddof=1)) if len(err) > 1 else float("nan")
    num = np.sum((y_true - y_true.mean()) * (y_pred - y_pred.mean()))
    den = np.sqrt(
        np.sum((y_true - y_true.mean()) ** 2) * np.sum((y_pred - y_pred.mean()) ** 2)
    )
    r = float(num / den) if den > 0 else float("nan")
    bhs5 = float(np.mean(np.abs(err) <= 5.0))
    bhs10 = float(np.mean(np.abs(err) <= 10.0))
    bhs15 = float(np.mean(np.abs(err) <= 15.0))
    return {
        "mae": mae,
        "rmse": rmse,
        "me": me,
        "sd_error": sd,
        "r_pearson": r,
        "bhs_5": bhs5,
        "bhs_5_10": bhs10,
        "bhs_5_10_15": bhs15,
        "aami_strato14": float(abs(me) <= 5.0 and sd <= 8.0),
    }


def metricas_clasificacion(
    y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[Any] | None = None
) -> dict[str, float]:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels)),
    }


@dataclass(frozen=True)
class EsquemaFold:
    indice: int
    sujetos_train: frozenset[str]
    sujetos_val: frozenset[str]


def esquema_cv(
    abt: pd.DataFrame,
    grupo: str = "subject_id",
    n_splits: int = 5,
    semilla: int = SEMILLA_DEFAULT,
    sobre: str = "train",
) -> list[EsquemaFold]:
    base = abt[abt["split"] == sobre]
    sujetos = sorted(base[grupo].astype(str).unique())
    if len(sujetos) < n_splits:
        raise ValueError(
            f"Se requieren al menos {n_splits} sujetos sobre '{sobre}' "
            f"para la CV; hay {len(sujetos)}."
        )
    pliegues: list[EsquemaFold] = []
    for i, (tr, va) in enumerate(subject_group_kfold(sujetos, n_splits, semilla)):
        pliegues.append(
            EsquemaFold(
                indice=i, sujetos_train=frozenset(tr), sujetos_val=frozenset(va)
            )
        )
    return pliegues


def validacion_agrupada(
    abt: pd.DataFrame,
    target: str,
    tarea: str,
    grupo: str = "subject_id",
    n_splits: int = 5,
    semilla: int = SEMILLA_DEFAULT,
    modelo: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    if modelo is None:
        if tarea == "regresion":
            modelo = lambda: LinearRegression()
        else:
            modelo = lambda: LogisticRegression(max_iter=2000, random_state=semilla)

    fabrica = modelo
    pliegues = esquema_cv(abt, grupo, n_splits, semilla, sobre="train")
    filas: list[dict[str, Any]] = []
    features = [c for c in abt.columns if c.startswith("feat_")]
    numericas = tuple(features)

    for fold in pliegues:
        train_mask = abt[grupo].astype(str).isin(fold.sujetos_train)
        val_mask = abt[grupo].astype(str).isin(fold.sujetos_val)
        Xtr, ytr = abt.loc[train_mask, numericas], abt.loc[train_mask, target]
        Xva, yva = abt.loc[val_mask, numericas], abt.loc[val_mask, target]
        if len(Xva) == 0 or len(Xtr) == 0:
            continue

        from src.modeling.pipeline import ajustar, construir_pipeline, transformar

        pipe = construir_pipeline(numericas)
        pipe = ajustar(pipe, Xtr.assign(_subj=abt.loc[train_mask, grupo]))
        Xtr_t = transformar(pipe, Xtr)
        Xva_t = transformar(pipe, Xva)

        est = fabrica()
        if hasattr(est, "set_params"):
            est.set_params(**{k: v for k, v in kwargs.items() if k != "sample_weight"})
        est.fit(Xtr_t, ytr.to_numpy())
        y_pred = est.predict(Xva_t)

        metricas = (
            metricas_regresion(yva.to_numpy(), y_pred)
            if tarea == "regresion"
            else metricas_clasificacion(yva.to_numpy(), y_pred)
        )
        filas.append(
            {
                "fold": fold.indice,
                "n_sujetos_val": len(fold.sujetos_val),
                "n_val": len(yva),
                **metricas,
            }
        )
    return pd.DataFrame(filas)


def con_early_stopping(
    abt: pd.DataFrame,
    target: str,
    tarea: str,
    *,
    validacion_fraccion: float = 0.15,
    paciencia: int = 10,
    semilla: int = SEMILLA_DEFAULT,
    grupo: str = "subject_id",
) -> dict[str, Any]:
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Con_early_stopping requiere 'lightgbm' (uv add lightgbm)."
        ) from exc

    train = abt[abt["split"] == "train"]
    sujetos = sorted(train[grupo].astype(str).unique())
    rng = np.random.RandomState(semilla)
    sujetos = rng.permutation(sujetos)
    n_es = max(4 if len(sujetos) >= 10 else 1, round(len(sujetos) * max(0.20, validacion_fraccion)))
    es_sujetos = set(sujetos[:n_es])
    fit_sujetos = set(sujetos[n_es:])

    features = [c for c in train.columns if c.startswith("feat_")]
    from src.modeling.pipeline import ajustar, construir_pipeline, transformar

    pipe = construir_pipeline(tuple(features))
    fit_mask = train[grupo].astype(str).isin(fit_sujetos)
    pipe = ajustar(
        pipe, train.loc[fit_mask, features].assign(_subj=train.loc[fit_mask, grupo])
    )

    Xfit = transformar(pipe, train.loc[fit_mask, features])
    yfit = train.loc[fit_mask, target]
    Xes = transformar(
        pipe, train.loc[train[grupo].astype(str).isin(es_sujetos), features]
    )
    yes = train.loc[train[grupo].astype(str).isin(es_sujetos), target]

    from lightgbm import early_stopping, log_evaluation

    if tarea == "regresion":
        est = LGBMRegressor(
            n_estimators=2000,
            random_state=semilla,
            n_jobs=-1,
            verbosity=-1,
        )
    else:
        est = LGBMClassifier(
            n_estimators=2000,
            random_state=semilla,
            n_jobs=-1,
            verbosity=-1,
        )
    est.fit(
        Xfit,
        yfit.to_numpy(),
        eval_X=Xes,
        eval_y=yes.to_numpy(),
        callbacks=[early_stopping(paciencia), log_evaluation(0)],
    )
    y_pred = est.predict(Xes)
    metricas = (
        metricas_regresion(yes.to_numpy(), y_pred)
        if tarea == "regresion"
        else metricas_clasificacion(yes.to_numpy(), y_pred)
    )
    return {
        "n_arboles_elegidos": int(est.best_iteration_ or est.n_estimators),
        "n_sujetos_fit": len(fit_sujetos),
        "n_sujetos_early_stop": len(es_sujetos),
        "metricas_early_stop": metricas,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FASE 3 - Bloque 5: CV por sujeto")
    p.add_argument("--abt-dir", type=Path, default=None)
    p.add_argument("--target", type=str, default="sbp_mmhg")
    p.add_argument(
        "--tarea", choices=("regresion", "clasificacion"), default="regresion"
    )
    p.add_argument("--grupo", type=str, default="subject_id")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    args = p.parse_args(argv)

    from src.modeling.config import ConfigFase3
    from src.modeling.data_access import cargar_datos

    cfg = ConfigFase3(abt_dir=args.abt_dir or ConfigFase3().abt_dir)
    cfg.preparar_salidas()
    abt = cargar_datos(cfg)

    tabla = validacion_agrupada(
        abt,
        args.target,
        args.tarea,
        grupo=args.grupo,
        n_splits=args.n_splits,
        semilla=args.semilla,
    )
    print(tabla.to_string(index=False))
    salida = cfg.out_base / "cv_folds.csv"
    tabla.to_csv(salida, index=False)
    print(f"[validation] pliegues guardados en {salida}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
