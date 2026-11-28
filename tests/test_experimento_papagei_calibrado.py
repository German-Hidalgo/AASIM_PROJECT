from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modeling.experimento_papagei_calibrado import (
    COLS_FM_DELTA,
    delta_embeddings,
    evaluar,
    preparar,
)
from src.modeling.modo_calibrado import columnas_delta, preparar_datos_calibrados


def _abt(n_pacientes: int = 24, ventanas: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    filas = []
    for p in range(n_pacientes):
        split = "train" if p < 14 else ("val" if p < 20 else "test")
        pas_base = 105.0 + 3.0 * p
        for w in range(ventanas):
            delta = rng.normal(0, 6)
            filas.append(
                {
                    "subject_id": f"SUBJ-{p:05d}",
                    "split": split,
                    "win_index": w,
                    "sbp_mmhg": pas_base + delta,
                    "feat_pat_pie_media_ms": 650 - 0.8 * delta + rng.normal(0, 2),
                    "feat_hrv_mean_nn_ms": 800 + rng.normal(0, 30),
                    "feat_ppg_curtosis": 3 + rng.normal(0, 0.3),
                    "feat_demo_edad": 40.0 + p,
                    "feat_demo_sexo_m": float(p % 2),
                }
            )
    return pd.DataFrame(filas)


def _emb(abt: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "subject_id": abt["subject_id"].astype(str).to_numpy(),
            "win_index": abt["win_index"].astype(np.int64).to_numpy(),
            "emb": list(rng.normal(size=(len(abt), 512)).astype(np.float32)),
        }
    )


def test_el_test_no_entra() -> None:
    abt = _abt()
    d = preparar(abt, _emb(abt))
    test = set(abt.loc[abt["split"] == "test", "subject_id"])
    for clave in ("tr", "va", "df_calib"):
        assert not set(d[clave]["subject_id"]) & test
    res = evaluar(abt, _emb(abt), semilla=42, verificar_oficial=False)
    assert not set(res["predicciones_val"]["subject_id"]) & test


def test_delta_de_la_calibracion_promedio_es_cero() -> None:
    abt = _abt()
    dev = abt[abt["split"].isin(["train", "val"])]
    df_calib, _ = preparar_datos_calibrados(dev, k_calibracion=3)
    D = delta_embeddings(df_calib, df_calib, _emb(abt))
    medias = pd.DataFrame(D).groupby(df_calib["subject_id"].to_numpy()).mean()
    np.testing.assert_allclose(medias.to_numpy(), 0.0, atol=1e-5)


def test_pca_no_cambia_si_se_alteran_los_embeddings_de_val() -> None:
    abt = _abt()
    emb = _emb(abt)
    a = preparar(abt, emb)
    alterado = emb.copy()
    val = set(abt.loc[abt["split"] == "val", "subject_id"])
    alterado["emb"] = [
        e * 30 + 5 if s in val else e
        for s, e in zip(alterado["subject_id"], alterado["emb"], strict=True)
    ]
    b = preparar(abt, alterado)
    np.testing.assert_allclose(
        a["tr_fm"][list(COLS_FM_DELTA)].to_numpy(), b["tr_fm"][list(COLS_FM_DELTA)].to_numpy()
    )


def test_aparecen_las_32_columnas_y_columnas_delta_las_incluye() -> None:
    abt = _abt()
    d = preparar(abt, _emb(abt))
    assert len(COLS_FM_DELTA) == 32
    assert set(COLS_FM_DELTA) <= set(d["tr_fm"].columns)
    assert not set(COLS_FM_DELTA) & set(d["tr"].columns)
    con = columnas_delta(d["tr_fm"], True)
    assert set(COLS_FM_DELTA) <= set(con)
    assert len(con) == len(columnas_delta(d["tr"], True)) + 32
    assert not any(c.startswith("delta_feat_demo_") for c in con)


@pytest.mark.parametrize("verificar", [True])
def test_lightgbm_reproduce_el_modo_calibrado_oficial(verificar: bool) -> None:
    abt = _abt()
    res = evaluar(abt, _emb(abt), semilla=42, verificar_oficial=verificar)
    v = res["verificacion_vs_oficial"]
    assert v["realizada"] and v["diferencia_mmhg"] <= 0.01
    assert isinstance(res["papagei_mejora_calibrado"], bool)
