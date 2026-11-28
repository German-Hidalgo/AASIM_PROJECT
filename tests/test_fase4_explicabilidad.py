from __future__ import annotations

import numpy as np
import pandas as pd
from synthetic_fase4 import abt_sintetica, predicciones_sinteticas

from src.evaluation import explicabilidad as ex
from src.modeling.escalera_modelos import ajustar_escalon, predecir_escalon


def test_contribuciones_ridge_suman_la_prediccion() -> None:
    abt = abt_sintetica()
    train = abt[abt["split"] == "train"]
    val = abt[abt["split"] == "val"]
    m = ajustar_escalon("3_ridge_nucleo", train, semilla=0)
    contrib = ex.contribuciones(m, val)
    assert np.allclose(contrib.sum(axis=1) + m.estimador.intercept_, predecir_escalon(m, val))


def test_contribuciones_lightgbm_suman_la_prediccion() -> None:
    abt = abt_sintetica(n_train=80)
    train = abt[abt["split"] == "train"]
    val = abt[abt["split"] == "val"]
    m = ajustar_escalon("4_lightgbm_regularizado", train, semilla=0, verbose=False)
    contrib = ex.contribuciones(m, val)
    sesgo = m.estimador.booster_.predict(
        np.zeros((1, len(m.columnas))), pred_contrib=True
    )[0, -1]
    assert np.allclose(contrib.sum(axis=1) + sesgo, predecir_escalon(m, val), atol=1e-6)


def test_subgrupo_pequeno_es_insuficiente() -> None:
    df = predicciones_sinteticas(n_pacientes=60)
    vit = sorted(df["subject_id"].unique())[:3]
    df["source"] = np.where(df["subject_id"].isin(vit), "VitalDB", "MIMIC")
    eq = ex.equidad(df, q=12.0, corte=135.0, umbral_hta=140.0, min_pac=20, n_boot=0, semilla=0)
    assert eq["subgrupos"]["fuente"]["VitalDB (quirófano)"]["estado"] == "insuficiente"
    assert eq["subgrupos"]["fuente"]["MIMIC (UCI)"]["estado"] == "ok"
    assert "cociente_disparidad" not in eq["criterios"]["fuente"]
    assert eq["criterios"]["estrato_pas"]["entra_en_criterio"] is False


def test_marcar_criticos() -> None:
    df = pd.DataFrame({"y_true": [150.0, 110, 130, 145], "y_pred": [118.0, 141, 146, 150]})
    crit = ex.marcar_criticos(df, 15.0)
    assert list(crit) == [True, True, True, False]


def test_smd_signo() -> None:
    a = pd.Series([2.0, 2.1, 1.9, 2.0])
    b = pd.Series([1.0, 1.1, 0.9, 1.0])
    assert ex.smd(a, b) > 0.2


def test_sensibilidad_requiere_minimo_de_hipertensos() -> None:
    df = predicciones_sinteticas(n_pacientes=60)
    eq = ex.equidad(df, q=12.0, corte=135.0, umbral_hta=140.0, min_pac=20, n_boot=0, semilla=0)
    for grupos in eq["subgrupos"].values():
        for f in grupos.values():
            if f["n_hta"] < ex.MIN_POSITIVOS_SENSIBILIDAD:
                assert f["sensibilidad"] is None
            else:
                assert f["sensibilidad"] is not None
