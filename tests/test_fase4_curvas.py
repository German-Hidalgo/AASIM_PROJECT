from __future__ import annotations

import numpy as np
import pandas as pd
from synthetic_fase4 import (
    abt_sintetica,
    config_tmp,
    escribir_abt,
    escribir_entradas,
    predicciones_sinteticas,
)

from src.evaluation import curvas


def test_auc_de_un_puntaje_perfecto_es_1() -> None:
    df = predicciones_sinteticas(n_pacientes=60)
    df["y_pred"] = df["y_true"]
    d = curvas.discriminacion(df, 140.0, n_boot=20, semilla=0)
    assert np.isclose(d["por_paciente"]["auc"]["est"], 1.0)
    assert np.isclose(d["por_ventana"]["auc"]["est"], 1.0)


def test_pr_linea_base_es_la_prevalencia() -> None:
    df = predicciones_sinteticas(n_pacientes=80)
    df["y_pred"] = 130.0
    d = curvas.discriminacion(df, 140.0, n_boot=10, semilla=0)
    assert np.isclose(d["por_paciente"]["ap"]["est"], d["prevalencia_paciente"])
    assert np.isclose(d["por_paciente"]["auc"]["est"], 0.5)


def test_ece_de_probabilidades_perfectas_es_casi_cero() -> None:
    rng = np.random.default_rng(0)
    prob = rng.uniform(0, 1, 50_000)
    y = (rng.uniform(0, 1, prob.size) < prob).astype(int)
    assert curvas.ece(prob, y) < 0.02
    assert curvas.ece(np.clip(prob + 0.3, 0, 1), y) > 0.1


def test_calibracion_regresion_detecta_regresion_a_la_media() -> None:
    rng = np.random.default_rng(1)
    y = rng.uniform(100, 180, 2000)
    pred_contraida = 140 + 0.5 * (y - 140) + rng.normal(0, 2, y.size)
    cal = curvas.calibracion_regresion(y, pred_contraida)
    assert cal["pendiente_b"] > 1.5
    assert cal["pendiente_pred_sobre_real"] < 0.6
    assert cal["regresion_a_la_media"]
    cal_ok = curvas.calibracion_regresion(y, y + rng.normal(0, 2, y.size))
    assert abs(cal_ok["pendiente_b"] - 1.0) < 0.05
    assert not cal_ok["regresion_a_la_media"]


def test_bland_altman_limites() -> None:
    y = np.array([100.0, 110, 120, 130])
    pred = y + np.array([1.0, -1, 1, -1])
    ba = curvas.bland_altman(y, pred)
    assert np.isclose(ba["sesgo"], 0.0)
    assert ba["lim_sup"] > 0 > ba["lim_inf"]


def test_ejecutar_curvas_con_modelos(tmp_path) -> None:
    cfg = config_tmp(tmp_path, n_bootstrap=10)
    abt = abt_sintetica()
    escribir_abt(cfg, abt)
    dev = abt[abt["split"].isin(["train", "val"])]
    pac = sorted(dev["subject_id"].unique())
    pliegue = {s: i % 5 for i, s in enumerate(pac)}
    oof = pd.DataFrame({
        "subject_id": dev["subject_id"], "win_index": dev["win_index"], "split": dev["split"],
        "pliegue": dev["subject_id"].map(pliegue), "escalon": "3_ridge_nucleo",
        "y_true": dev["sbp_mmhg"], "y_pred": dev["sbp_mmhg"] + np.random.default_rng(0).normal(0, 6, len(dev)),
        "source": dev["source"], "biological_sex": dev["biological_sex"], "age": dev["age"],
    })
    escribir_entradas(cfg, oof)
    res = curvas.ejecutar(cfg)
    assert res["test"].startswith("pendiente")
    assert "permutacion" in res["importancia"]
    sf = res["importancia"]["sentido_fisiologico"]
    assert sf["detalle"]["feat_pat_pico_media_ms"]["signo_efecto"] < 0
    assert (cfg.figura_dir / "roc_140_dev.png").is_file()
