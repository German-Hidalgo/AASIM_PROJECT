from __future__ import annotations

import numpy as np
import synthetic_pulsedb as sp

from src.serving.inferencia import features_de_ventana


def _ventana() -> tuple[np.ndarray, np.ndarray]:
    v = sp.ventana_sintetica(np.random.default_rng(4), 250.0, 72.0, seed=21,
                             retardo_equipo_ms=450.0)
    return v["ecg"], v["ppg"]


def test_con_edad_y_sexo_la_fila_los_trae() -> None:
    ecg, ppg = _ventana()
    fila = features_de_ventana(ecg, ppg, 125.0, edad=60, sexo="F")
    assert fila["feat_demo_edad"] == 60.0
    assert fila["feat_demo_sexo_m"] == 0.0
    fila_m = features_de_ventana(ecg, ppg, 125.0, edad=45.5, sexo="M")
    assert fila_m["feat_demo_sexo_m"] == 1.0


def test_sin_edad_ni_sexo_no_se_inventan() -> None:
    ecg, ppg = _ventana()
    fila = features_de_ventana(ecg, ppg, 125.0)
    assert "feat_demo_edad" not in fila
    assert "feat_demo_sexo_m" not in fila
    fila_nan = features_de_ventana(ecg, ppg, 125.0, edad=float("nan"), sexo="X")
    assert "feat_demo_edad" not in fila_nan
    assert "feat_demo_sexo_m" not in fila_nan
