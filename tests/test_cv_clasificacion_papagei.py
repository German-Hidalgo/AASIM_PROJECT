from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.modeling.cv_clasificacion_papagei import evaluar


def _abt(n_pacientes: int = 30, ventanas: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    filas = []
    for p in range(n_pacientes):
        split = "train" if p < 18 else ("val" if p < 24 else "test")
        pas_base = 100.0 + 2.8 * p
        for w in range(ventanas):
            filas.append(
                {
                    "subject_id": f"SUBJ-{p:05d}",
                    "split": split,
                    "win_index": w,
                    "sbp_mmhg": pas_base + rng.normal(0, 4),
                    "feat_hrv_mean_nn_ms": 800 + rng.normal(0, 30),
                    "feat_ppg_curtosis": 3 + rng.normal(0, 0.3),
                    "feat_pat_pie_media_ms": 600 + rng.normal(0, 20),
                    "feat_pat_pie_sd_ms": abs(rng.normal(8, 2)),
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


@pytest.fixture(scope="module")
def resultado() -> tuple[pd.DataFrame, dict]:
    abt = _abt()
    return abt, evaluar(abt, _emb(abt), n_pliegues=3, semilla=42)


def test_las_filas_de_test_no_aparecen_en_la_oof(resultado) -> None:
    abt, res = resultado
    test = set(abt.loc[abt["split"] == "test", "subject_id"])
    assert not set(res["oof"]["subject_id"]) & test


def test_variantes_con_los_mismos_pliegues(resultado) -> None:
    _, res = resultado
    sin, con = res["indices"]["sin_papagei"], res["indices"]["con_papagei"]
    assert len(sin) == len(con) == 3
    for (tr_a, te_a), (tr_b, te_b) in zip(sin, con, strict=True):
        np.testing.assert_array_equal(tr_a, tr_b)
        np.testing.assert_array_equal(te_a, te_b)


def test_con_papagei_tiene_32_columnas_mas(resultado) -> None:
    _, res = resultado
    n = res["resumen"]["n_columnas"]
    assert n["con_papagei"] == n["sin_papagei"] + 32
    assert n["sin_papagei"] == 4
    clf = res["clasificacion"]
    assert set(clf["variante"]) == {"sin_papagei", "con_papagei"}
    assert (clf.loc[clf["variante"] == "con_papagei", "n_columnas"] == n["con_papagei"]).all()


def test_resumen_trae_las_decisiones(resultado) -> None:
    _, res = resultado
    r = res["resumen"]
    for clave in (
        "papagei_mejora_clasificacion",
        "alcanza_auc_0_70",
        "diferencias_pareadas",
        "ic_delta_auc_paciente_binaria",
        "medias",
    ):
        assert clave in r
    assert isinstance(r["papagei_mejora_clasificacion"], bool)
    assert isinstance(r["alcanza_auc_0_70"], bool)
