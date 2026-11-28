from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling.evaluacion_calibrado import FIGURAS, evaluar, generar_figuras


def _abt(n_pacientes: int = 30, ventanas: int = 25) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    filas = []
    for p in range(n_pacientes):
        split = "val" if p % 3 == 0 else "train"
        pas_base = 100.0 + p * 3.0
        for w in range(ventanas):
            delta = rng.normal(0, 6)
            filas.append(
                {
                    "subject_id": f"S{p:03d}",
                    "split": split,
                    "win_index": w,
                    "sbp_mmhg": pas_base + delta,
                    "feat_pat_pico_media_ms": 250.0
                    - 0.6 * (pas_base + delta)
                    + rng.normal(0, 1),
                    "feat_ecg_picos_lpm": 72.0 + rng.normal(0, 2),
                }
            )
    return pd.DataFrame(filas)


def test_evaluar_reporta_modelo_y_solo_calibracion() -> None:
    res = evaluar(_abt(), split="val", k_calibracion=3)
    assert res["n_pacientes"] == 10
    assert res["n_ventanas"] == 10 * (25 - 3)
    for clave in ("modelo", "solo_calibracion"):
        for nivel in ("ventana", "paciente"):
            assert 0.0 <= res[clave][nivel]["auc"] <= 1.0
    assert isinstance(res["meta_auc_superada"], bool)


def test_generar_figuras_crea_las_siete(tmp_path) -> None:
    res = evaluar(_abt(), split="val", k_calibracion=3)
    rutas = generar_figuras(res, tmp_path)
    assert {r.name for r in rutas} == set(FIGURAS)
    assert all(r.stat().st_size > 0 for r in rutas)
