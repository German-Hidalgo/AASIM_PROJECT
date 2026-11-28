from __future__ import annotations

import numpy as np
import pandas as pd
from synthetic_fase5 import config5_tmp, predicciones_sinteticas

from src.fase5 import clasificacion as cl


def test_score_perfecto_gain_y_lift() -> None:
    n, n_pos = 1000, 50
    y = np.r_[np.ones(n_pos), np.zeros(n - n_pos)].astype(int)
    score = y + np.linspace(0, 0.1, n)
    prev = n_pos / n
    assert cl.gain_en(y, score, prev) == 1.0
    t = cl.tabla_lift_gain(y, score)
    assert np.isclose(t.loc[0, "lift"], min(1 / prev, n / t.loc[0, "n"]))


def test_score_aleatorio_gain_10() -> None:
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=20_000) < 0.05).astype(int)
    score = rng.uniform(size=y.size)
    assert abs(cl.gain_en(y, score, 0.10) - 0.10) <= 0.05


def _df(y: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"subject_id": [f"S{i}" for i in range(len(y))], "y_true": y, "y_pred": pred})


def test_hipotension_modelo_perfecto_auc_1(tmp_path) -> None:
    cfg = config5_tmp(tmp_path, n_bootstrap=10)
    y = np.r_[np.linspace(70, 85, 10), np.linspace(100, 170, 190)]
    r = cl.analizar_evento(_df(y, y.copy()), 90.0, "menor", cfg, 0)
    assert r["estado"] == "ok"
    assert np.isclose(r["auc"], 1.0)


def test_matriz_tres_clases_sin_nan_con_260() -> None:
    y = np.array([100.0, 130.0, 150.0, 260.0, 280.0])
    m = cl.matriz_tres_clases(_df(y, y.copy()))
    assert m["n_pacientes"] == 5
    assert np.sum(m["matriz"]) == 5
    assert m["kappa_cuadratico"] == 1.0


def test_kappa_perfecto() -> None:
    s = pd.Series(["normotenso", "elevada", "hipertensa"])
    assert cl.kappa_cuadratico(s, s)[0] == 1.0


def test_estados_no_raro_e_insuficiente(tmp_path) -> None:
    cfg = config5_tmp(tmp_path, n_bootstrap=5)
    y = np.r_[np.full(30, 170.0), np.full(70, 120.0)]
    assert cl.analizar_evento(_df(y, y.copy()), 160.0, "mayor", cfg, 0)["estado"] == "no_raro"
    y = np.r_[np.full(2, 190.0), np.full(98, 120.0)]
    assert cl.analizar_evento(_df(y, y.copy()), 180.0, "mayor", cfg, 0)["estado"] == "insuficiente"


def test_figura_roc_sin_ax_sigue_guardando(tmp_path) -> None:
    from src.evaluation.curvas import figura_roc

    df = predicciones_sinteticas(n_pacientes=40)
    ruta = figura_roc(df, 140.0, [], tmp_path / "roc.png", "prueba")
    assert ruta is not None and ruta.is_file()
