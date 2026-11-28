from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modeling.experimento_papagei import (
    COLS_FM,
    N_COMPONENTES,
    con_pcs,
    cruzar_desarrollo,
    evaluar,
    pcs_del_pliegue,
)


def _abt(n_pacientes: int = 20, ventanas: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    filas = []
    for p in range(n_pacientes):
        split = "train" if p < 12 else ("val" if p < 16 else "test")
        pas_base = 105.0 + 4.0 * p
        for w in range(ventanas):
            pas = pas_base + rng.normal(0, 4)
            filas.append(
                {
                    "subject_id": f"SUBJ-{p:05d}",
                    "split": split,
                    "win_index": w,
                    "source": "MIMIC" if p % 2 else "VitalDB",
                    "biological_sex": "M" if p % 3 else "F",
                    "age": 40.0 + p,
                    "sbp_mmhg": pas,
                    "feat_hrv_mean_nn_ms": 800 + rng.normal(0, 30),
                    "feat_ppg_curtosis": 3 + rng.normal(0, 0.3),
                    "feat_pat_pie_sd_ms": abs(rng.normal(8, 2)),
                    "feat_ecg_rms": 0.3 + rng.normal(0, 0.02),
                    "feat_demo_edad": 40.0 + p,
                }
            )
    return pd.DataFrame(filas)


def _emb(abt: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "subject_id": abt["subject_id"].astype(str).to_numpy(),
            "win_index": abt["win_index"].astype(np.int64).to_numpy(),
            "emb": list(rng.normal(size=(len(abt), 512)).astype(np.float32)),
        }
    )


def test_las_filas_de_test_quedan_fuera() -> None:
    abt = _abt()
    base, E = cruzar_desarrollo(abt, _emb(abt))
    assert set(base["split"]) == {"train", "val"}
    assert len(base) == int(abt["split"].isin(["train", "val"]).sum())
    assert E.shape == (len(base), 512)


def test_embedding_faltante_da_error() -> None:
    abt = _abt()
    emb = _emb(abt)
    dev = emb["subject_id"].isin(abt.loc[abt["split"] == "train", "subject_id"])
    emb = emb.drop(index=emb[dev].index[0])
    with pytest.raises(ValueError, match="sin embedding"):
        cruzar_desarrollo(abt, emb)


def test_pca_se_ajusta_solo_con_entrenamiento() -> None:
    rng = np.random.default_rng(2)
    E_tr = rng.normal(size=(120, 512)).astype(np.float32)
    E_te = rng.normal(size=(30, 512)).astype(np.float32)
    E_te_alterado = E_te * 50.0 + 7.0
    Z_tr1, _ = pcs_del_pliegue(E_tr, E_te, semilla=3)
    Z_tr2, _ = pcs_del_pliegue(E_tr, E_te_alterado, semilla=3)
    np.testing.assert_allclose(Z_tr1, Z_tr2)
    _, Z_a = pcs_del_pliegue(E_tr, E_te, semilla=3)
    _, Z_b = pcs_del_pliegue(E_tr, np.vstack([E_te, E_te_alterado])[: len(E_te)], semilla=3)
    np.testing.assert_allclose(Z_a, Z_b)


def test_salen_32_columnas_fm_y_no_tocan_la_abt() -> None:
    abt = _abt()
    columnas_antes = list(abt.columns)
    copia = abt.copy()
    df = con_pcs(abt.head(10), np.zeros((10, N_COMPONENTES)))
    assert [c for c in df.columns if c.startswith("feat_fm_pc")] == list(COLS_FM)
    assert len(COLS_FM) == 32

    res = evaluar(abt, _emb(abt), n_pliegues=3, semilla=42)
    assert list(abt.columns) == columnas_antes
    pd.testing.assert_frame_equal(abt, copia)
    assert not any(c.startswith("feat_fm_") for c in abt.columns)
    oof = res["predicciones_oof"]
    assert not oof["split"].eq("test").any()
    assert set(oof["escalon"]) == set(res["metricas"])
    m = res["metricas"]
    assert m["6b_lightgbm_mas_fm"]["n_columnas"] == m["4_lightgbm_regularizado"]["n_columnas"] + 32
    assert isinstance(res["papagei_aporta"], bool)
