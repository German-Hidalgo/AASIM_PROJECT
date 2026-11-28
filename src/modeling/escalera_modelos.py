from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import SEMILLA_DEFAULT, ConfigFase3
from src.modeling.validacion_cruzada import (
    UMBRAL_HIPERTENSION,
    mae_por_paciente,
    pesos_por_paciente,
    pliegues_por_paciente,
)

AUC_MIN: float = 0.65
AUC_DE_MAX: float = 0.10
BRECHA_MAX_PCT: float = 30.0
N_BOOTSTRAP: int = 2000
NIVEL_IC: float = 0.95
ESCALERA_PRINCIPAL: tuple[str, ...] = (
    "1_dummy",
    "3_ridge_nucleo",
    "4_lightgbm_regularizado",
)
ESCALONES_ANEXO: tuple[str, ...] = ("5_red_hibrida",)
PAT_PERMITIDAS_SIN_CALIBRAR: tuple[str, ...] = ("feat_pat_pie_sd_ms", "feat_pat_valida")
PAT_EXCLUIDAS_SIN_CALIBRAR: tuple[str, ...] = (
    "feat_pat_pie_media_ms",
    "feat_pat_n_latidos",
)
OUT_V2: Path = Path(__file__).resolve().parents[2] / "results" / "modeling" / "fase3_v2"
REFERENCIAS_LITERATURA: tuple[dict[str, str], ...] = (
    {
        "fuente": "González et al. 2023",
        "mase": "0.80-0.95",
        "nota": "sin calibración, partición por paciente: 5-20 % de mejora sobre la media",
    },
    {
        "fuente": "Moulaeifard et al. 2025 (PulseDB, CalibFree)",
        "mase": "~0.85",
        "nota": "frente a predecir la mediana",
    },
)
FRACCION_EARLY_STOP: float = 0.20
PACIENCIA_LGBM: int = 50

ESCALONES: dict[str, str] = {
    "1_dummy": "Dummy (media)",
    "2_lineal_pat": "Lineal solo PAT",
    "3_ridge_nucleo": "Ridge Núcleo Fisiológico",
    "4_lightgbm_regularizado": "LightGBM Regularizado",
    "5_red_hibrida": "Red Híbrida LSTM ‖ Conv1D",
}
COLS_NUCLEO_EXTRA: tuple[str, ...] = (
    "feat_hrv_mean_nn_ms",
    "feat_ecg_picos_lpm",
    "feat_ppg_curtosis",
    "feat_ppg_asimetria",
    "feat_demo_edad",
    "feat_demo_sexo_m",
)
PARAMS_LGBM: dict[str, Any] = {
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 50,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 2.0,
    "verbose": -1,
}
ALFA_RIDGE: float = 10.0
COLUMNAS_META: tuple[str, ...] = ("source", "biological_sex", "age")


def normalizar_escalon(nombre: str) -> str:
    if nombre in ESCALONES:
        return nombre
    n = nombre.lower()
    for clave, id_ in (
        ("dummy", "1_dummy"),
        ("lineal", "2_lineal_pat"),
        ("nucleo", "3_ridge_nucleo"),
        ("ridge", "3_ridge_nucleo"),
        ("lightgbm", "4_lightgbm_regularizado"),
        ("lgbm", "4_lightgbm_regularizado"),
        ("hibrida", "5_red_hibrida"),
    ):
        if clave in n:
            return id_
    raise ValueError(f"Escalón desconocido: {nombre!r}. Válidos: {list(ESCALONES)}")


def columnas_escalon(id_escalon: str, columnas: Any, calibrado: bool = False) -> list[str]:
    id_escalon = normalizar_escalon(id_escalon)
    todas = sorted(c for c in columnas if str(c).startswith("feat_"))
    if not calibrado:
        todas = [c for c in todas if c not in PAT_EXCLUIDAS_SIN_CALIBRAR]
    pat = [c for c in todas if c.startswith("feat_pat_")]
    if id_escalon == "2_lineal_pat":
        return pat
    if id_escalon == "3_ridge_nucleo":
        nucleo = [c for c in todas if c.startswith("feat_pat_") or c in COLS_NUCLEO_EXTRA]
        return nucleo or todas
    if id_escalon == "5_red_hibrida":
        raise ValueError("La red híbrida usa secuencias de latidos, no columnas de la ABT.")
    return todas


def estimador_escalon(
    id_escalon: str, semilla: int, deterministico: bool = False
) -> Any:
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import Ridge

    id_escalon = normalizar_escalon(id_escalon)
    if id_escalon == "1_dummy":
        return DummyRegressor(strategy="mean")
    if id_escalon in ("2_lineal_pat", "3_ridge_nucleo"):
        return Ridge(alpha=ALFA_RIDGE, random_state=semilla)
    if id_escalon == "4_lightgbm_regularizado":
        from lightgbm import LGBMRegressor

        extra: dict[str, Any] = (
            {"deterministic": True, "force_row_wise": True, "num_threads": 1}
            if deterministico
            else {}
        )
        return LGBMRegressor(**PARAMS_LGBM, random_state=semilla, **extra)
    raise ValueError(f"El escalón {id_escalon} no es un estimador tabular.")


def hiperparametros_escalon(id_escalon: str) -> dict[str, Any]:
    id_escalon = normalizar_escalon(id_escalon)
    if id_escalon == "1_dummy":
        return {"estrategia": "media"}
    if id_escalon in ("2_lineal_pat", "3_ridge_nucleo"):
        return {
            "alpha": ALFA_RIDGE,
            "peso": "1/n_ventanas por paciente",
            "preproceso": "imputación mediana + escalado robusto mediana/IQR + recorte ±5 IQR",
        }
    if id_escalon == "4_lightgbm_regularizado":
        return {
            **PARAMS_LGBM,
            "paciencia_early_stopping": PACIENCIA_LGBM,
            "fraccion_pacientes_early_stopping": FRACCION_EARLY_STOP,
        }
    return {"ver": "red_hibrida.ConfigHibrida (dimensionada por pacientes)"}


@dataclass
class ModeloEscalon:
    id_escalon: str
    pipeline: Any
    estimador: Any
    columnas: list[str]
    semilla: int
    n_arboles: int | None = None
    info: dict[str, Any] = field(default_factory=dict)


def ajustar_escalon(
    id_escalon: str,
    df_fit: pd.DataFrame,
    target: str = "sbp_mmhg",
    semilla: int = SEMILLA_DEFAULT,
    deterministico: bool = False,
    grupo: str = "subject_id",
    verbose: bool = True,
) -> ModeloEscalon:
    from src.modeling.pipeline import ajustar, construir_pipeline, transformar

    id_escalon = normalizar_escalon(id_escalon)
    df_fit = df_fit.reset_index(drop=True)
    cols = columnas_escalon(id_escalon, df_fit.columns)
    if not cols:
        raise ValueError(f"El escalón {id_escalon} no tiene columnas disponibles.")
    sujetos = df_fit[grupo].astype(str).to_numpy()
    y = df_fit[target].to_numpy(dtype=float)
    est = estimador_escalon(id_escalon, semilla, deterministico)

    es_lgbm = id_escalon == "4_lightgbm_regularizado"
    if es_lgbm:
        m_fit, m_es = _separar_early_stop(sujetos, semilla)
        if not m_es.any() and verbose:
            print(
                "[escalera] AVISO: sin pacientes para la parada temprana; LightGBM "
                f"entrena los {PARAMS_LGBM['n_estimators']} árboles completos.",
                flush=True,
            )
    else:
        m_fit = np.ones(len(df_fit), dtype=bool)
        m_es = ~m_fit

    pipe = ajustar(construir_pipeline(tuple(cols)), df_fit.loc[m_fit, cols])
    if id_escalon in ("2_lineal_pat", "3_ridge_nucleo"):
        _verificar_transformacion_robusta(pipe)
    Xfit = transformar(pipe, df_fit.loc[m_fit, cols]).to_numpy(dtype=float)
    w = pesos_por_paciente(sujetos[m_fit])
    n_arboles = None
    if es_lgbm and m_es.any():
        import lightgbm

        Xes = transformar(pipe, df_fit.loc[m_es, cols]).to_numpy(dtype=float)
        est.fit(
            Xfit,
            y[m_fit],
            sample_weight=w,
            eval_set=[(Xes, y[m_es])],
            eval_sample_weight=[pesos_por_paciente(sujetos[m_es])],
            callbacks=[
                lightgbm.early_stopping(PACIENCIA_LGBM, verbose=False),
                lightgbm.log_evaluation(0),
            ],
        )
        n_arboles = int(est.best_iteration_ or PARAMS_LGBM["n_estimators"])
    else:
        try:
            est.fit(Xfit, y[m_fit], sample_weight=w)
        except TypeError:
            est.fit(Xfit, y[m_fit])
        if es_lgbm:
            n_arboles = int(PARAMS_LGBM["n_estimators"])
    return ModeloEscalon(
        id_escalon=id_escalon,
        pipeline=pipe,
        estimador=est,
        columnas=cols,
        semilla=semilla,
        n_arboles=n_arboles,
        info={
            "n_pacientes_ajuste": int(len(set(sujetos[m_fit]))),
            "n_pacientes_early_stop": int(len(set(sujetos[m_es]))),
        },
    )


def _verificar_transformacion_robusta(pipe: Any) -> None:
    if "escalado_robusto" not in pipe.pasos or pipe.recorte_iqr is None:
        raise ValueError(
            "Ridge requiere escalado robusto (mediana/IQR) con recorte; el pipeline "
            f"tiene pasos={pipe.pasos} y recorte_iqr={pipe.recorte_iqr}."
        )


def matriz_escalon(modelo: ModeloEscalon, df: pd.DataFrame) -> np.ndarray:
    from src.modeling.pipeline import transformar

    return transformar(modelo.pipeline, df[modelo.columnas]).to_numpy(dtype=float)


def predecir_escalon(modelo: ModeloEscalon, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(modelo.estimador.predict(matriz_escalon(modelo, df)), dtype=float)


def _meta(df: pd.DataFrame, col: str) -> np.ndarray:
    if col in df.columns:
        return df[col].to_numpy()
    return np.full(len(df), np.nan)


def tabla_predicciones(
    df: pd.DataFrame,
    pred: np.ndarray,
    escalon: str,
    target: str = "sbp_mmhg",
    pliegue: int | None = None,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "subject_id": df["subject_id"].astype(str).to_numpy(),
            "win_index": (
                df["win_index"].to_numpy() if "win_index" in df.columns else -1
            ),
            "split": _meta(df, "split"),
        }
    )
    if pliegue is not None:
        out["pliegue"] = int(pliegue)
    out["escalon"] = escalon
    out["y_true"] = df[target].to_numpy(dtype=float)
    out["y_pred"] = np.asarray(pred, dtype=float)
    for c in COLUMNAS_META:
        out[c] = _meta(df, c)
    return out


def _auc_hipertension(y_mmhg: np.ndarray, pred_mmhg: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    etiqueta = (np.asarray(y_mmhg) >= UMBRAL_HIPERTENSION).astype(int)
    if len(np.unique(etiqueta)) < 2:
        return float("nan")
    return float(roc_auc_score(etiqueta, np.asarray(pred_mmhg)))


def _separar_early_stop(
    sujetos_tr: np.ndarray, semilla: int
) -> tuple[np.ndarray, np.ndarray]:
    unicos = np.array(sorted(set(sujetos_tr)))
    rng = np.random.RandomState(semilla)
    rng.shuffle(unicos)
    n_es = max(1, round(FRACCION_EARLY_STOP * len(unicos)))
    if len(unicos) - n_es < 1:
        n_es = 0
    es = np.isin(sujetos_tr, unicos[:n_es])
    return ~es, es


def _escalon_hibrida(
    dir_secuencias: Path,
    n_pliegues: int,
    semilla: int,
    meta: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[escalera] torch no está instalado: se omite la red híbrida.", flush=True)
        return None
    from src.features.secuencias_latidos import CARACTERISTICAS_LATIDO, cargar_particion
    from src.modeling.red_hibrida import (
        ConfigHibrida,
        RedHibrida,
        _concatenar,
        _subconjunto,
        contar_parametros,
        dimensionar_para,
    )

    try:
        pool = cargar_particion(dir_secuencias, "train")
    except FileNotFoundError:
        print(
            f"[escalera] No hay secuencias en {dir_secuencias}: se omite la red híbrida.",
            flush=True,
        )
        return None
    try:
        pool = _concatenar(pool, cargar_particion(dir_secuencias, "val"))
    except FileNotFoundError:
        pass

    sujetos = np.asarray(pool["sujeto"], dtype=str)
    y = np.asarray(pool["y_sbp"], dtype=float)
    win = np.asarray(pool.get("win_index", np.full(len(y), -1)))
    estrato = {
        s: int(np.median(y[sujetos == s]) >= UMBRAL_HIPERTENSION) for s in set(sujetos)
    }
    pliegues = pliegues_por_paciente(sujetos, estrato, n_pliegues, semilla)
    maes_tr: list[float] = []
    maes_val: list[float] = []
    aucs: list[float] = []
    filas_oof: list[pd.DataFrame] = []
    for i, (tr, te) in enumerate(pliegues):
        m_fit, m_es = _separar_early_stop(sujetos[tr], semilla + i)
        idx_fit, idx_es = tr[m_fit], tr[m_es]
        if idx_es.size == 0:
            print(
                f"[escalera] AVISO: híbrida, pliegue {i + 1} sin pacientes para la "
                "parada temprana; se omite el pliegue.",
                flush=True,
            )
            continue
        base_cfg = ConfigHibrida(semilla=semilla + i)
        cfg = dimensionar_para(len(set(sujetos[idx_fit])), base=base_cfg)
        if contar_parametros(cfg) > contar_parametros(base_cfg):
            cfg = base_cfg
        red = RedHibrida(cfg)
        red.fit(
            _subconjunto(pool, _mascara(len(y), idx_fit)),
            _subconjunto(pool, _mascara(len(y), idx_es)),
        )
        d_tr = _subconjunto(pool, _mascara(len(y), tr))
        d_te = _subconjunto(pool, _mascara(len(y), te))
        pred_tr, pred_te = red.predict(d_tr), red.predict(d_te)
        maes_tr.append(mae_por_paciente(y[tr], pred_tr, sujetos[tr]))
        maes_val.append(mae_por_paciente(y[te], pred_te, sujetos[te]))
        aucs.append(_auc_hipertension(y[te], pred_te))
        filas_oof.append(
            pd.DataFrame(
                {
                    "subject_id": sujetos[te],
                    "win_index": win[te],
                    "pliegue": i,
                    "escalon": "5_red_hibrida",
                    "y_true": y[te],
                    "y_pred": pred_te,
                }
            )
        )
        print(f"[escalera] híbrida pliegue {i + 1}/{len(pliegues)} listo", flush=True)
    if not maes_val:
        return None
    oof = pd.concat(filas_oof, ignore_index=True)
    if meta is not None and not meta.empty:
        oof = oof.merge(meta, on="subject_id", how="left")
    for c in ("split", *COLUMNAS_META):
        if c not in oof.columns:
            oof[c] = np.nan
    return {
        "maes_tr": maes_tr,
        "maes_val": maes_val,
        "aucs": aucs,
        "n_features": len(CARACTERISTICAS_LATIDO),
        "oof": oof,
    }


def _mascara(n: int, idx: np.ndarray) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    m[idx] = True
    return m


def _fila_resultado(
    id_mod: str,
    nombre: str,
    n_features: int | None,
    maes_tr: list[float],
    maes_val: list[float],
    aucs: list[float],
) -> dict[str, Any]:
    mae_tr_media = float(np.mean(maes_tr))
    mae_val_media = float(np.mean(maes_val))
    brecha = (
        float((mae_val_media - mae_tr_media) / mae_tr_media)
        if mae_tr_media > 0
        else float("inf")
    )
    aucs_validos = [a for a in aucs if not np.isnan(a)]
    auc_media = float(np.mean(aucs_validos)) if aucs_validos else float("nan")
    auc_de = (
        float(np.std(aucs_validos, ddof=1)) if len(aucs_validos) > 1 else float("nan")
    )
    return {
        "id": id_mod,
        "nombre": nombre,
        "n_features": n_features,
        "mae_train_paciente": round(mae_tr_media, 3),
        "mae_val_paciente": round(mae_val_media, 3),
        "mae_val_paciente_por_pliegue": [round(float(m), 3) for m in maes_val],
        "mae_val_paciente_de": (
            round(float(np.std(maes_val, ddof=1)), 3) if len(maes_val) > 1 else None
        ),
        "brecha_val_train_pct": round(brecha * 100.0, 1),
        "auc_media": round(auc_media, 3) if not np.isnan(auc_media) else None,
        "auc_de": round(auc_de, 3) if not np.isnan(auc_de) else None,
        "hiperparametros": hiperparametros_escalon(id_mod),
    }


def ic_bootstrap_mejora(
    oof: pd.DataFrame,
    escalon: str,
    referencia: str = "1_dummy",
    n_boot: int = N_BOOTSTRAP,
    nivel: float = NIVEL_IC,
    semilla: int = SEMILLA_DEFAULT,
) -> dict[str, float]:
    def _mae_pac(nombre: str) -> pd.Series:
        d = oof[oof["escalon"] == nombre]
        err = (d["y_pred"] - d["y_true"]).abs()
        return err.groupby(d["subject_id"].astype(str)).mean()

    ref, mod = _mae_pac(referencia), _mae_pac(escalon)
    comunes = ref.index.intersection(mod.index)
    dif = (ref.loc[comunes] - mod.loc[comunes]).to_numpy(dtype=float)
    if dif.size == 0:
        return {"diferencia_media": float("nan"), "ic_inf": float("nan"),
                "ic_sup": float("nan"), "n_pacientes": 0}
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, dif.size, size=(n_boot, dif.size))
    medias = dif[idx].mean(axis=1)
    alfa = (1.0 - nivel) / 2.0
    return {
        "diferencia_media": float(dif.mean()),
        "ic_inf": float(np.quantile(medias, alfa)),
        "ic_sup": float(np.quantile(medias, 1.0 - alfa)),
        "n_pacientes": int(dif.size),
        "n_bootstrap": int(n_boot),
        "nivel": float(nivel),
    }


def aplicar_criterios(
    resultados: list[dict[str, Any]], oof: pd.DataFrame, semilla: int = SEMILLA_DEFAULT
) -> tuple[str | None, str | None]:
    mae_dummy = next(r["mae_val_paciente"] for r in resultados if r["id"] == "1_dummy")
    elegido_id = elegido = None
    for r in resultados:
        r["mase"] = round(r["mae_val_paciente"] / mae_dummy, 4) if mae_dummy > 0 else None
        r["mejora_vs_dummy_pct"] = round(
            100.0 * (mae_dummy - r["mae_val_paciente"]) / mae_dummy, 1
        )
        if r["id"] == "1_dummy":
            r["ic_bootstrap_mejora_mmhg"] = None
            cumple_mejora = False
        else:
            ic = ic_bootstrap_mejora(oof, r["id"], semilla=semilla)
            r["ic_bootstrap_mejora_mmhg"] = {
                k: (round(v, 3) if isinstance(v, float) else v) for k, v in ic.items()
            }
            cumple_mejora = bool(np.isfinite(ic["ic_inf"]) and ic["ic_inf"] > 0)
        cumple_brecha = r["brecha_val_train_pct"] <= BRECHA_MAX_PCT
        cumple_auc = (
            r["auc_media"] is not None
            and r["auc_de"] is not None
            and r["auc_media"] >= AUC_MIN
            and r["auc_de"] <= AUC_DE_MAX
        )
        r["cumple_mejora_significativa"] = cumple_mejora
        r["cumple_brecha"] = bool(cumple_brecha)
        r["cumple_auc"] = bool(cumple_auc)
        r["cumple_criterios"] = bool(cumple_mejora and cumple_brecha and cumple_auc)
        r["anexo"] = r["id"] in ESCALONES_ANEXO
        if r["cumple_criterios"] and not r["anexo"] and elegido is None:
            elegido_id, elegido = r["id"], r["nombre"]
    return elegido_id, elegido


def evaluar_escalera(
    abt: pd.DataFrame,
    target: str = "sbp_mmhg",
    n_pliegues: int = 5,
    semilla: int = SEMILLA_DEFAULT,
    dir_secuencias: Path | None = None,
    anexo_hibrida: bool = False,
) -> dict[str, Any]:
    base = abt[abt["split"].isin(["train", "val"])].reset_index(drop=True)
    if base.empty:
        raise ValueError("ABT sin particiones train/val.")

    sujetos = base["subject_id"].astype(str).to_numpy()
    y_reg = base[target].to_numpy(dtype=float)

    estrato = {
        s: int(np.median(y_reg[sujetos == s]) >= UMBRAL_HIPERTENSION)
        for s in set(sujetos)
    }
    pliegues = pliegues_por_paciente(sujetos, estrato, n_pliegues, semilla)

    ids: list[str] = []
    for id_mod in ESCALERA_PRINCIPAL:
        if id_mod == "4_lightgbm_regularizado":
            try:
                import lightgbm  # noqa: F401
            except ImportError:
                print("[escalera] lightgbm no está instalado: se omite el escalón 4.",
                      flush=True)
                continue
        ids.append(id_mod)

    resultados: list[dict[str, Any]] = []
    filas_oof: list[pd.DataFrame] = []
    columnas_usadas: dict[str, list[str]] = {}

    for id_mod in ids:
        maes_val: list[float] = []
        maes_tr: list[float] = []
        aucs: list[float] = []
        n_cols = 0
        for i, (tr, te) in enumerate(pliegues):
            modelo = ajustar_escalon(
                id_mod, base.loc[tr], target=target, semilla=semilla + i
            )
            n_cols = len(modelo.columnas)
            columnas_usadas[id_mod] = list(modelo.columnas)
            pred_tr = predecir_escalon(modelo, base.loc[tr])
            pred_te = predecir_escalon(modelo, base.loc[te])

            maes_tr.append(mae_por_paciente(y_reg[tr], pred_tr, sujetos[tr]))
            maes_val.append(mae_por_paciente(y_reg[te], pred_te, sujetos[te]))
            aucs.append(_auc_hipertension(y_reg[te], pred_te))
            filas_oof.append(
                tabla_predicciones(base.loc[te], pred_te, id_mod, target, pliegue=i)
            )

        resultados.append(
            _fila_resultado(id_mod, ESCALONES[id_mod], n_cols, maes_tr, maes_val, aucs)
        )

    if anexo_hibrida and dir_secuencias is not None:
        cols_meta = [c for c in ("split", *COLUMNAS_META) if c in base.columns]
        meta = (
            base.assign(subject_id=base["subject_id"].astype(str))
            .groupby("subject_id")[cols_meta]
            .first()
            .reset_index()
        )
        hib = _escalon_hibrida(dir_secuencias, n_pliegues, semilla, meta=meta)
        if hib is not None:
            resultados.append(
                _fila_resultado(
                    "5_red_hibrida",
                    ESCALONES["5_red_hibrida"] + " (anexo)",
                    hib["n_features"],
                    hib["maes_tr"],
                    hib["maes_val"],
                    hib["aucs"],
                )
            )
            filas_oof.append(hib["oof"])

    oof = pd.concat(filas_oof, ignore_index=True)
    columnas_oof = [
        "subject_id",
        "win_index",
        "split",
        "pliegue",
        "escalon",
        "y_true",
        "y_pred",
        *COLUMNAS_META,
    ]
    oof = oof[[c for c in columnas_oof if c in oof.columns]]

    mae_dummy = float(
        next(r["mae_val_paciente"] for r in resultados if r["id"] == "1_dummy")
    )
    elegido_id, elegido = aplicar_criterios(resultados, oof, semilla)

    return {
        "version_escalera": "v2",
        "n_pliegues": n_pliegues,
        "semilla": semilla,
        "target": target,
        "n_pacientes": len(set(sujetos)),
        "n_ventanas_dev": len(base),
        "n_features_abt": int(sum(str(c).startswith("feat_") for c in abt.columns)),
        "mae_dummy_referencia": mae_dummy,
        "criterio": {
            "mejora_significativa": (
                f"IC {int(100 * NIVEL_IC)} % bootstrap por paciente de "
                "MAE_dummy - MAE_modelo con límite inferior > 0"
            ),
            "n_bootstrap": N_BOOTSTRAP,
            "brecha_max_pct": BRECHA_MAX_PCT,
            "auc_min": AUC_MIN,
            "auc_de_max": AUC_DE_MAX,
            "sustituye_a": "MAE <= 0.85 x MAE_dummy y AUC >= 0.70 (criterio v1)",
        },
        "criterio_auc": {"auc_min": AUC_MIN, "auc_de_max": AUC_DE_MAX},
        "escalones_excluidos": {
            "2_lineal_pat": "la PAT absoluta incluye el retardo del equipo (no comparable "
            "entre pacientes); se usa solo en el modo calibrado",
            "5_red_hibrida": "anexo: rindió menos que LightGBM (18.77 vs 18.54) con "
            "brecha del 10 %; con pocos pacientes ganan los modelos de características",
        },
        "pat_sin_calibrar": {
            "excluidas": list(PAT_EXCLUIDAS_SIN_CALIBRAR),
            "permitidas": list(PAT_PERMITIDAS_SIN_CALIBRAR),
        },
        "columnas_por_escalon": columnas_usadas,
        "modelo_seleccionado_optimo": elegido or "Ninguno_cumplio_criterio",
        "modelo_seleccionado": elegido_id,
        "escalera": resultados,
        "comparacion_literatura": comparacion_literatura(resultados),
        "predicciones_oof": oof,
    }


def comparacion_literatura(resultados: list[dict[str, Any]]) -> list[dict[str, Any]]:
    filas: list[dict[str, Any]] = [
        {
            "fuente": f"AASIM - {r['nombre']}",
            "mase": r.get("mase"),
            "nota": f"MAE {r['mae_val_paciente']:.2f} mmHg, CV por paciente, sin calibración",
        }
        for r in resultados
        if r["id"] != "1_dummy"
    ]
    return filas + [dict(ref) for ref in REFERENCIAS_LITERATURA]


def _fmt(v: Any, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if isinstance(v, bool):
        return "sí" if v else "no"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}"
    return str(v)


def _filas_escalera(res: dict[str, Any]) -> dict[str, dict[str, Any]]:
    mae_d = res.get("mae_dummy_referencia")
    out = {}
    for r in res.get("escalera", []):
        r = dict(r)
        if r.get("mase") is None and mae_d:
            r["mase"] = r["mae_val_paciente"] / mae_d
        out[r["id"]] = r
    return out


def tabla_antes_despues(
    antes: dict[str, Any],
    despues: dict[str, Any],
    etiqueta_antes: str = "v1.1.0 (escalera v1)",
    etiqueta_despues: str = "v1.2.0 (escalera v2)",
) -> str:
    fa, fd = _filas_escalera(antes), _filas_escalera(despues)
    lineas = [
        f"| Escalón | MAE {etiqueta_antes} | MAE {etiqueta_despues} | MASE antes | "
        "MASE después | AUC antes | AUC después | Brecha antes (%) | Brecha después (%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for id_ in sorted(set(fa) | set(fd)):
        a, d = fa.get(id_, {}), fd.get(id_, {})
        nombre = (d or a).get("nombre", id_)
        lineas.append(
            f"| {nombre} | {_fmt(a.get('mae_val_paciente'))} | "
            f"{_fmt(d.get('mae_val_paciente'))} | {_fmt(a.get('mase'), 3)} | "
            f"{_fmt(d.get('mase'), 3)} | {_fmt(a.get('auc_media'), 3)} | "
            f"{_fmt(d.get('auc_media'), 3)} | {_fmt(a.get('brecha_val_train_pct'), 1)} | "
            f"{_fmt(d.get('brecha_val_train_pct'), 1)} |"
        )
    lineas += [
        "",
        f"Modelo elegido antes: **{antes.get('modelo_seleccionado') or 'ninguno'}** · "
        f"después: **{despues.get('modelo_seleccionado') or 'ninguno'}**.",
    ]
    return "\n".join(lineas)


def tabla_criterios(res: dict[str, Any]) -> str:
    lineas = [
        "| Escalón | MAE | MASE | Δ vs Dummy (IC 95 %) | Brecha (%) | AUC ± DE | "
        "Mejora sig. | Brecha OK | AUC OK | Cumple |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["escalera"]:
        ic = r.get("ic_bootstrap_mejora_mmhg") or {}
        txt_ic = (
            f"{_fmt(ic.get('diferencia_media'))} [{_fmt(ic.get('ic_inf'))}; "
            f"{_fmt(ic.get('ic_sup'))}]"
            if ic
            else "-"
        )
        lineas.append(
            f"| {r['nombre']} | {_fmt(r['mae_val_paciente'])} | {_fmt(r.get('mase'), 3)} | "
            f"{txt_ic} | {_fmt(r['brecha_val_train_pct'], 1)} | "
            f"{_fmt(r['auc_media'], 3)} ± {_fmt(r['auc_de'], 3)} | "
            f"{_fmt(r.get('cumple_mejora_significativa'))} | {_fmt(r.get('cumple_brecha'))} | "
            f"{_fmt(r.get('cumple_auc'))} | {_fmt(r.get('cumple_criterios'))} |"
        )
    return "\n".join(lineas)


def tabla_literatura(res: dict[str, Any]) -> str:
    lineas = ["| Fuente | MASE | Nota |", "|---|---|---|"]
    for f in res.get("comparacion_literatura", []):
        lineas.append(f"| {f['fuente']} | {_fmt(f['mase'], 3)} | {f['nota']} |")
    return "\n".join(lineas)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Paso 7 v2 - Escalera de modelos regularizados.")
    p.add_argument("--abt-dir", type=Path, default=None)
    p.add_argument(
        "--abt-version",
        type=str,
        default=None,
        help="versión de la ABT (p. ej. 1.1.0); por defecto la vigente del manifiesto",
    )
    p.add_argument("--pliegues", type=int, default=5)
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument("--out", type=Path, default=OUT_V2)
    p.add_argument(
        "--antes",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "results" / "modeling" / "fase3" / "escalera_modelos.json",
        help="JSON de la escalera anterior para la tabla antes/después",
    )
    p.add_argument(
        "--anexo-hibrida",
        action="store_true",
        help="evalúa también la red híbrida como anexo (no compite)",
    )
    p.add_argument(
        "--secuencias",
        type=Path,
        default=Path("data/processed/secuencias"),
        help="secuencias de latidos para el anexo de la red híbrida",
    )
    args = p.parse_args(argv)

    from src.modeling.abt import cargar_abt

    cfg = ConfigFase3(semilla=args.semilla, abt_dir=args.abt_dir or ConfigFase3().abt_dir)
    abt = cargar_abt(cfg.abt_dir, version=args.abt_version)
    res = evaluar_escalera(
        abt,
        target=cfg.target,
        n_pliegues=args.pliegues,
        semilla=args.semilla,
        dir_secuencias=args.secuencias,
        anexo_hibrida=args.anexo_hibrida,
    )
    res["abt_version"] = args.abt_version or "vigente"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    oof = res.pop("predicciones_oof")
    oof_file = out_dir / "predicciones_oof.csv"
    oof.to_csv(oof_file, index=False)
    res["predicciones_oof_csv"] = oof_file.name
    out_file = out_dir / "escalera_modelos.json"
    out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Escalera de modelos v2 (sin calibración)",
        "",
        f"ABT: {res['abt_version']} · {res['n_pacientes']} pacientes · "
        f"{res['n_ventanas_dev']} ventanas de desarrollo · {res['n_features_abt']} feat_*.",
        "",
        "## Decisión",
        "",
        tabla_criterios(res),
        "",
        f"Modelo seleccionado: **{res['modelo_seleccionado'] or 'ninguno'}**.",
        "",
        "## Comparación con la literatura (MASE = MAE_modelo / MAE_dummy)",
        "",
        tabla_literatura(res),
    ]
    if args.antes and Path(args.antes).exists():
        antes = json.loads(Path(args.antes).read_text(encoding="utf-8"))
        md += ["", "## Antes / después", "", tabla_antes_despues(antes, res)]
    (out_dir / "escalera_modelos.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[escalera] Resultado en {out_file}, OOF en {oof_file} y tabla en "
          f"{out_dir / 'escalera_modelos.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
