from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling.baselines import entrenar_baselines, pruebas_fuga_modelo
from src.modeling.classification import construir_clases
from src.modeling.tuning import ablation_features
from src.modeling.validation import con_early_stopping


def _generar_abt_sintetica(n_pacientes: int = 15, ventanas_por_paciente: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    filas = []
    for i in range(n_pacientes):
        sid = f"SUBJ-{i:05d}"
        split = "val" if i < 3 else "train"
        pas_base = 110.0 + i * 5.0
        for w in range(ventanas_por_paciente):
            pas = pas_base + rng.normal(0, 4)
            fila = {
                "subject_id": sid,
                "split": split,
                "sbp_mmhg": pas,
                "feat_ecg_rms": float(rng.uniform(0.1, 0.5)),
                "feat_ecg_freq_media_hz": float(rng.uniform(1.0, 2.5)),
                "feat_pat_pico_media_ms": float(280.0 - 0.5 * pas + rng.normal(0, 5)),
            }
            filas.append(fila)
    return pd.DataFrame(filas)


def test_construir_clases_frontera_140() -> None:
    df = pd.DataFrame({"sbp": [119.9, 120.0, 139.9, 140.0, 140.1, 160.0]})
    clases = construir_clases(df, target="sbp")
    assert clases.iloc[0] == "normotenso"
    assert clases.iloc[1] == "elevada"
    assert clases.iloc[2] == "elevada"
    assert clases.iloc[3] == "hipertensa"
    assert clases.iloc[4] == "hipertensa"
    assert clases.iloc[5] == "hipertensa"


def test_baselines_clasificacion_sin_error_float() -> None:
    abt = _generar_abt_sintetica()
    resultados = entrenar_baselines(abt, target="sbp_mmhg", tarea="clasificacion", semilla=42)
    assert len(resultados) > 0
    for r in resultados:
        assert r.tarea == "clasificacion"
        assert r.metrica_principal == "macro_f1"
        assert np.isfinite(r.valor)


def test_ablation_features_usa_ridge() -> None:
    abt = _generar_abt_sintetica()
    res = ablation_features(abt, target="sbp_mmhg", tarea="regresion", semilla=42, n_splits=2)
    assert not res.empty
    assert "mae" in res.columns
    assert "config" in res.columns
    assert "todas" in res["config"].values


def test_pruebas_fuga_modelo_ajuste_honesto() -> None:
    abt = _generar_abt_sintetica()
    fuga = pruebas_fuga_modelo(abt, target="sbp_mmhg", semilla=42, n_estimators=10)
    assert "mae_rf_split_aleatorio" in fuga
    assert "mae_rf_split_sujeto" in fuga
    assert "mae_rf_label_shuffle" in fuga
    assert np.isfinite(fuga["mae_rf_split_sujeto"])


def test_con_early_stopping_fraccion_pacientes() -> None:
    abt = _generar_abt_sintetica(n_pacientes=20)
    res = con_early_stopping(abt, target="sbp_mmhg", tarea="regresion", semilla=42)
    assert "n_arboles_elegidos" in res
    assert res["n_sujetos_early_stop"] >= 4
