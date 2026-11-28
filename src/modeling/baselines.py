from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import SEMILLA_DEFAULT, ConfigFase3


@dataclass(frozen=True)
class ResultadoModelo:
    nombre: str
    tarea: str
    metrica_principal: str
    valor: float
    metricas: dict[str, float]
    n_train: int
    n_val: int
    params: dict[str, Any]
    semilla: int


def modelos_baseline(tarea: str) -> dict[str, Any]:
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import SVC, SVR

    if tarea == "regresion":
        return {
            "Dummy": DummyRegressor(strategy="mean"),
            "Ridge": Ridge(),
            "SVR": SVR(),
        }
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "LogReg": LogisticRegression(max_iter=2000),
        "NaiveBayes": GaussianNB(),
        "SVM": SVC(probability=False),
    }


def _split_train_val(
    abt: pd.DataFrame, semilla: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train = abt[abt["split"] == "train"].copy()
    val = abt[abt["split"] == "val"].copy()
    col_features = sorted(c for c in abt.columns if c.startswith("feat_"))
    rng = np.random.RandomState(semilla)
    train = train.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    return train, val, col_features


def preparar_target(
    abt: pd.DataFrame, target: str, tarea: str
) -> tuple[pd.DataFrame, str]:
    abt2 = abt.copy()
    if tarea == "clasificacion":
        from src.modeling.classification import construir_clases

        abt2["_clase"] = construir_clases(abt2, target).astype(str)
        return abt2, "_clase"
    return abt2, target


def entrenar_baselines(
    abt: pd.DataFrame,
    target: str,
    tarea: str,
    semilla: int = SEMILLA_DEFAULT,
) -> list[ResultadoModelo]:
    from src.modeling.pipeline import ajustar, construir_pipeline, transformar
    from src.modeling.validation import metricas_clasificacion, metricas_regresion

    abt2, target_uso = preparar_target(abt, target, tarea)
    train, val, col_features = _split_train_val(abt2, semilla)
    pipe = construir_pipeline(tuple(col_features))
    pipe = ajustar(pipe, train[col_features].assign(_subj=train["subject_id"]))
    Xtr = transformar(pipe, train[col_features])
    ytr = train[target_uso].to_numpy() if tarea == "clasificacion" else train[target_uso].to_numpy(dtype=float)
    Xva = transformar(pipe, val[col_features])
    yva = val[target_uso].to_numpy() if tarea == "clasificacion" else val[target_uso].to_numpy(dtype=float)

    resultados: list[ResultadoModelo] = []
    for nombre, est_fabrica in modelos_baseline(tarea).items():
        est = est_fabrica
        if "random_state" in est.get_params():
            est.set_params(random_state=semilla)
        est.fit(Xtr, train[target_uso] if tarea == "clasificacion" else ytr)
        y_pred = est.predict(Xva)
        metricas = (
            metricas_regresion(yva, y_pred)
            if tarea == "regresion"
            else metricas_clasificacion(val[target_uso].to_numpy(), y_pred)
        )
        principal = "mae" if tarea == "regresion" else "macro_f1"
        resultados.append(
            ResultadoModelo(
                nombre=nombre,
                tarea=tarea,
                metrica_principal=principal,
                valor=float(metricas[principal]),
                metricas=metricas,
                n_train=len(Xtr),
                n_val=len(Xva),
                params=_parametros_publicos(est),
                semilla=semilla,
            )
        )
    return resultados


def _parametros_publicos(est: Any) -> dict[str, Any]:
    if not hasattr(est, "get_params"):
        return {}
    try:
        p = est.get_params()
        return {
            k: (str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v)
            for k, v in p.items()
        }
    except Exception:  # pragma: no cover  # noqa: BLE001
        return {}


def pruebas_fuga_modelo(
    abt: pd.DataFrame,
    target: str,
    semilla: int = SEMILLA_DEFAULT,
    n_estimators: int = 100,
) -> dict[str, Any]:
    from sklearn.ensemble import RandomForestRegressor

    from src.modeling.pipeline import ajustar, construir_pipeline, transformar

    rng = np.random.RandomState(semilla)
    train = abt[abt["split"] == "train"].copy()
    col_features = sorted(c for c in abt.columns if c.startswith("feat_"))

    sujetos = sorted(train["subject_id"].unique())
    rng.shuffle(sujetos)
    n_val = max(1, round(0.15 * len(sujetos)))
    val_sujetos = set(sujetos[:n_val])
    tr_sujetos = set(sujetos[n_val:])

    def preparar_par(
        sub_tr: pd.DataFrame, sub_va: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pipe = ajustar(
            construir_pipeline(tuple(col_features)),
            sub_tr[col_features].assign(_subj=sub_tr["subject_id"]),
        )
        Xtr = transformar(pipe, sub_tr[col_features]).to_numpy(dtype=float)
        ytr = sub_tr[target].to_numpy(dtype=float)
        Xva = transformar(pipe, sub_va[col_features]).to_numpy(dtype=float)
        yva = sub_va[target].to_numpy(dtype=float)
        return Xtr, ytr, Xva, yva

    def mae(Xtr, ytr, Xva, yva) -> float:
        m = RandomForestRegressor(
            n_estimators=n_estimators, random_state=semilla, n_jobs=-1
        )
        m.fit(Xtr, ytr)
        return float(np.mean(np.abs(m.predict(Xva) - yva)))

    train_sh = train.sample(frac=1.0, random_state=rng).reset_index(drop=True)
    n_tr = round(0.85 * len(train_sh))
    Xtr1, ytr1, Xva1, yva1 = preparar_par(train_sh.iloc[:n_tr], train_sh.iloc[n_tr:])
    mae_aleatorio = mae(Xtr1, ytr1, Xva1, yva1)

    df_tr2 = train[train["subject_id"].isin(tr_sujetos)]
    df_va2 = train[train["subject_id"].isin(val_sujetos)]
    Xtr2, ytr2, Xva2, yva2 = preparar_par(df_tr2, df_va2)
    mae_sujeto = mae(Xtr2, ytr2, Xva2, yva2)

    m = RandomForestRegressor(
        n_estimators=n_estimators, random_state=semilla, n_jobs=-1
    )
    y_shuffled = rng.permutation(ytr2.copy())
    Xtr3, ytr3 = Xtr2.copy(), y_shuffled
    m.fit(Xtr3, ytr3)
    yva3 = yva2
    mae_shuffle = float(np.mean(np.abs(m.predict(Xva2) - yva3)))

    return {
        "mae_rf_split_aleatorio": mae_aleatorio,
        "mae_rf_split_sujeto": mae_sujeto,
        "mae_rf_label_shuffle": mae_shuffle,
        "brecha_al_sujeto_mmhg": round(mae_aleatorio - mae_sujeto, 3),
        "shuffle_vs_dummy": round(mae_shuffle, 3),
        "n_sujetos_train": len(tr_sujetos),
        "n_sujetos_val": len(val_sujetos),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FASE 3 - Bloque 6: baselines y fuga")
    p.add_argument("--abt-dir", type=Path, default=None)
    p.add_argument("--target", type=str, default="sbp_mmhg")
    p.add_argument(
        "--tarea", choices=("regresion", "clasificacion"), default="regresion"
    )
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    args = p.parse_args(argv)

    from src.modeling.data_access import cargar_datos

    cfg = ConfigFase3(abt_dir=args.abt_dir or ConfigFase3().abt_dir)
    cfg.preparar_salidas()
    abt = cargar_datos(cfg)

    resultados = entrenar_baselines(abt, args.target, args.tarea, semilla=args.semilla)
    filas = [
        {
            "nombre": r.nombre,
            "tarea": r.tarea,
            "metrica_principal": r.metrica_principal,
            "valor": r.valor,
            **r.metricas,
            "n_train": r.n_train,
            "n_val": r.n_val,
            "semilla": r.semilla,
        }
        for r in resultados
    ]
    df = pd.DataFrame(filas)
    print(df.to_string(index=False))
    salida = cfg.out_base / "baselines.csv"
    df.to_csv(salida, index=False)
    print(f"[baselines] guardado en {salida}")

    if args.tarea == "regresion":
        fuga = pruebas_fuga_modelo(abt, args.target, semilla=args.semilla)
        print(json_fuga(fuga))
        (cfg.out_base / "pruebas_fuga.json").write_text(
            json.dumps(fuga, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
    return 0


def json_fuga(fuga: dict[str, Any]) -> str:
    from json import dumps

    return dumps(fuga, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    sys.exit(main())
