from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modeling.abt_demografia import COL_EDAD, COL_SEXO, anadir_demografia
from src.modeling.escalera_modelos import columnas_escalon


def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject_id": ["S1", "S2", "S3", "S4"],
            "age": [50, 60.5, 70, 80],
            "biological_sex": ["M", "F", "M", "F"],
            "feat_hrv_mean_nn_ms": [800.0, 900.0, 850.0, 950.0],
        }
    )


def test_anadir_demografia_copia_edad_y_codifica_sexo() -> None:
    df = _df()
    out = anadir_demografia(df)
    assert out[COL_EDAD].tolist() == [50.0, 60.5, 70.0, 80.0]
    assert out[COL_EDAD].dtype == float
    assert out[COL_SEXO].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert COL_EDAD not in df.columns
    pd.testing.assert_frame_equal(out[df.columns], df)


def test_edad_con_nan_lanza_error() -> None:
    df = _df()
    df.loc[1, "age"] = np.nan
    with pytest.raises(ValueError, match="age"):
        anadir_demografia(df)


def test_sexo_no_valido_lanza_error() -> None:
    df = _df()
    df.loc[2, "biological_sex"] = "X"
    with pytest.raises(ValueError, match="biological_sex"):
        anadir_demografia(df)


def test_falta_columna_age_lanza_error() -> None:
    with pytest.raises(ValueError, match="age"):
        anadir_demografia(_df().drop(columns=["age"]))


_COLS = [
    "subject_id",
    "feat_hrv_mean_nn_ms",
    "feat_ppg_curtosis",
    "feat_pat_pie_sd_ms",
    "feat_ecg_rms",
    COL_EDAD,
    COL_SEXO,
]


def test_ridge_nucleo_incluye_demografia() -> None:
    cols = columnas_escalon("3_ridge_nucleo", _COLS)
    assert {COL_EDAD, COL_SEXO} <= set(cols)


def test_lightgbm_incluye_demografia() -> None:
    cols = columnas_escalon("4_lightgbm_regularizado", _COLS)
    assert {COL_EDAD, COL_SEXO} <= set(cols)
