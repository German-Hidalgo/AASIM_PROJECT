from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling.escalera_modelos import evaluar_escalera
from src.modeling.modo_calibrado import (
    evaluar_modo_calibrado,
    preparar_datos_calibrados,
)


def _generar_abt_prueba(n_pacientes: int = 12, ventanas_por_paciente: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(100)
    filas = []
    for p in range(n_pacientes):
        sid = f"SUBJ-{p:03d}"
        split = "val" if p < 3 else "train"
        pas_base = 110.0 + p * 5.0
        pat_base = 300.0 - 0.6 * pas_base
        for w in range(ventanas_por_paciente):
            delta_p = rng.normal(0, 3.5)
            pas = pas_base + delta_p
            pat = pat_base - 0.5 * delta_p
            filas.append(
                {
                    "subject_id": sid,
                    "split": split,
                    "sbp_mmhg": pas,
                    "feat_pat_pico_media_ms": pat,
                    "feat_ecg_picos_lpm": 72.0 + rng.normal(0, 2),
                    "feat_ecg_rms": 0.25,
                }
            )
    return pd.DataFrame(filas)


def test_evaluar_escalera_ejecucion() -> None:
    abt = _generar_abt_prueba()
    res = evaluar_escalera(abt, target="sbp_mmhg", n_pliegues=3, semilla=42)

    assert "escalera" in res
    assert len(res["escalera"]) >= 3
    assert res["escalera"][0]["id"] == "1_dummy"
    assert "mae_val_paciente" in res["escalera"][0]
    assert "brecha_val_train_pct" in res["escalera"][0]
    assert "modelo_seleccionado_optimo" in res


def test_preparar_datos_calibrados_excluye_ventanas_calibracion() -> None:
    abt = _generar_abt_prueba(n_pacientes=6, ventanas_por_paciente=10)
    k_calib = 3
    df_calib, df_eval = preparar_datos_calibrados(abt, target="sbp_mmhg", k_calibracion=k_calib)

    assert len(df_calib) == 6 * k_calib
    assert len(df_eval) == 6 * (10 - k_calib)
    assert "delta_target" in df_eval.columns
    assert "delta_feat_pat_pico_media_ms" in df_eval.columns
    assert abs(df_eval["delta_target"].mean()) < 10.0


def test_evaluar_modo_calibrado_ejecucion() -> None:
    abt = _generar_abt_prueba(n_pacientes=8, ventanas_por_paciente=10)
    res = evaluar_modo_calibrado(abt, target="sbp_mmhg", k_calibracion=3, semilla=42)

    assert "modelos" in res
    assert "dummy_calibrado" in res["modelos"]
    assert "ridge_calibrado" in res["modelos"]
    assert res["modelos"]["ridge_calibrado"]["mae_pas"] > 0.0
    assert "variacion_intra_paciente_sd_mmhg" in res


def test_escalera_devuelve_oof_completas() -> None:
    abt = _generar_abt_prueba()
    res = evaluar_escalera(abt, target="sbp_mmhg", n_pliegues=3, semilla=42)
    oof = res["predicciones_oof"]
    n_dev = int(abt["split"].isin(["train", "val"]).sum())
    n_escalones = len(res["escalera"])
    assert len(oof) == n_dev * n_escalones
    assert oof["y_pred"].notna().all()
    assert set(oof["escalon"]) == {r["id"] for r in res["escalera"]}
    assert not oof.duplicated(subset=["escalon", "subject_id", "y_true"]).any()
    for r in res["escalera"]:
        assert "hiperparametros" in r


def test_modo_calibrado_reporta_error_por_distancia() -> None:
    abt = _generar_abt_prueba()
    res = evaluar_modo_calibrado(abt, target="sbp_mmhg", k_calibracion=3, semilla=42)
    dist = [f["distancia"] for f in res["error_por_distancia"]]
    assert dist == sorted(dist) and dist[0] == 1
