from __future__ import annotations

import json

import numpy as np
import pandas as pd
from synthetic_fase5 import (
    CORTES,
    config5_tmp,
    escribir_entradas,
    parametros_fase4,
    predicciones_sinteticas,
)

from src.fase5 import estratificacion as es

PARAMETROS = {"q_90": 12.0, "cortes": CORTES, "criterio_operativo": "sens_090"}


def test_estado_de_estratos(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    assert es.estado_estrato(3, cfg) == "suprimido"
    assert es.estado_estrato(10, cfg) == "insuficiente"
    assert es.estado_estrato(25, cfg) == "ok"


def test_estrato_suprimido_no_aparece_en_la_tabla(tmp_path) -> None:
    from src.fase5.tablas_latex_f5 import tabla_estratificacion

    cfg = config5_tmp(tmp_path)
    cfg.preparar()
    est = {"conjuntos": {"dev": {"fuente": {
        "estratos": {"ESTRATO_CHICO": {"n_pacientes": 3, "estado": "suprimido"},
                     "ESTRATO_GRANDE": {"n_pacientes": 40, "estado": "ok", "mae": 8.0}},
        "heterogeneidad": {}}}}}
    (cfg.out_dir / "estratificacion.json").write_text(json.dumps(est), encoding="utf-8")
    texto = tabla_estratificacion(cfg).read_text(encoding="utf-8")
    assert "ESTRATO\\_CHICO" not in texto and "ESTRATO_CHICO" not in texto
    assert "ESTRATO\\_GRANDE" in texto


def test_estrato_insuficiente_no_entra_a_la_heterogeneidad(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    df = predicciones_sinteticas(n_pacientes=60)
    pocos = sorted(df["subject_id"].unique())[:10]
    df["source"] = np.where(df["subject_id"].isin(pocos), "VitalDB", "MIMIC")
    res, _ = es.evaluar_conjunto(df, None, PARAMETROS, cfg, semilla=0)
    assert res["fuente"]["estratos"]["VitalDB (quirófano)"]["estado"] == "insuficiente"
    assert "VitalDB (quirófano)" not in res["fuente"]["heterogeneidad"]
    assert "MIMIC (UCI)" in res["fuente"]["heterogeneidad"]


def test_terciles_de_calidad_se_aplican_con_los_cortes_de_dev() -> None:
    rng = np.random.default_rng(0)
    dev = pd.Series(rng.uniform(0.5, 1.0, 90))
    test = pd.Series(np.r_[rng.uniform(0.5, 1.0, 30), [0.1, 1.5]])
    bins = es.cortes_terciles(dev)
    esperado = pd.cut(test, bins=bins, include_lowest=True, labels=False)
    obtenido = es.aplicar_terciles(test, bins)
    assert obtenido.notna().all()
    assert list(obtenido.str[1].astype(int) - 1) == list(esperado.astype(int))


def _tabla_pacientes(dif: float) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    a = rng.normal(10, 1, 40) + dif
    b = rng.normal(10, 1, 120)
    return pd.DataFrame({"var": ["A"] * 40 + ["B"] * 120, "mae": np.r_[a, b]})


def test_peor_que_resto_exige_significancia_y_relevancia() -> None:
    h = es.heterogeneidad(_tabla_pacientes(8.0), "var", ["A", "B"], n_boot=300, semilla=0)
    assert h["A"]["peor_que_resto"] is True
    h = es.heterogeneidad(_tabla_pacientes(0.5), "var", ["A", "B"], n_boot=300, semilla=0)
    assert h["A"]["peor_que_resto"] is False


def test_holm() -> None:
    aj = es.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(aj["a"], 0.03) and np.isclose(aj["c"], 0.06) and np.isclose(aj["b"], 0.06)


def test_sin_abt_las_tecnicas_quedan_pendientes(tmp_path) -> None:
    cfg = config5_tmp(tmp_path, n_bootstrap=10)
    parametros_fase4(cfg)
    escribir_entradas(cfg.fase4, predicciones_sinteticas(n_pacientes=60, split="mixto"))
    res = es.ejecutar(cfg)
    dev = res["conjuntos"]["dev"]
    assert res["variables_tecnicas"]["estado"].startswith("pendiente")
    assert isinstance(dev["calidad_senal"], str) and dev["calidad_senal"].startswith("pendiente")
    assert "estratos" in dev["sexo"]
    assert res["conjuntos"]["test"].startswith("pendiente")
