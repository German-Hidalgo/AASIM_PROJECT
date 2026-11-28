from __future__ import annotations

import numpy as np
from synthetic_fase4 import config_tmp, escribir_entradas, predicciones_sinteticas

from src.evaluation import validez_clinica as vc
from src.evaluation import validez_tecnica as vt


def test_cobertura_conformal_cercana_al_nominal() -> None:
    cal = predicciones_sinteticas(n_pacientes=600, ventanas=5, efecto_paciente=6, ruido=4, semilla=1)
    nuevo = predicciones_sinteticas(n_pacientes=600, ventanas=5, efecto_paciente=6, ruido=4, semilla=2)
    res = (cal["y_pred"] - cal["y_true"]).abs().to_numpy()
    q = vt.cuantil_conformal(res, cal["subject_id"].to_numpy(), alfa=0.10)
    cob = vt.cobertura(nuevo, q)["cobertura_ventana"]
    assert abs(cob - 0.90) <= 0.03


def test_cuantil_por_paciente_es_mas_ancho() -> None:
    cal = predicciones_sinteticas(n_pacientes=300, ventanas=6, semilla=4)
    res = (cal["y_pred"] - cal["y_true"]).abs().to_numpy()
    s = cal["subject_id"].to_numpy()
    assert vt.cuantil_conformal_paciente(res, s) >= vt.cuantil_conformal(res, s)


def test_grado_bhs_en_los_bordes() -> None:
    assert vt.grado_bhs(0.60, 0.85, 0.95) == "A"
    assert vt.grado_bhs(0.5999, 0.85, 0.95) == "B"
    assert vt.grado_bhs(0.50, 0.75, 0.90) == "B"
    assert vt.grado_bhs(0.40, 0.65, 0.85) == "C"
    assert vt.grado_bhs(0.39, 0.99, 0.99) == "D"


def test_aami_marco() -> None:
    assert vt.cumple_aami(-4.9, 7.9)
    assert not vt.cumple_aami(5.1, 7.0)
    assert not vt.cumple_aami(0.0, 8.1)


def test_corte_de_sensibilidad_090_cumple() -> None:
    from src.evaluation.estadistica import agregar_por_paciente

    df = predicciones_sinteticas(n_pacientes=200, semilla=5)
    cortes = vc.cortes_por_umbral(df, (140.0,), dict(vc.COSTOS_DEFAULT))["140"]
    ag = agregar_por_paciente(df)
    y_bin = (ag["y"] >= 140).to_numpy()
    pos = ag["pred"].to_numpy() >= cortes["sens_090"]
    assert pos[y_bin].mean() >= 0.90
    assert cortes["sens_090"] <= cortes["youden"] + 50
    assert all(np.isfinite(v) for v in cortes.values())


def test_beneficio_neto_de_ninguno_es_cero_y_todos_coincide() -> None:
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=500) < 0.3).astype(int)
    pts = vc.PTS_DECISION
    assert vc.beneficio_neto(y, np.zeros(500), pts) == [0.0] * len(pts)
    assert np.allclose(vc.beneficio_neto(y, np.ones(500), pts), vc.beneficio_todos(y.mean(), pts))


def test_ejecutar_validez_sin_test(tmp_path) -> None:
    cfg = config_tmp(tmp_path, n_bootstrap=10)
    oof = predicciones_sinteticas(n_pacientes=80, split="mixto")
    escribir_entradas(cfg, oof)
    tec = vt.ejecutar(cfg)
    assert tec["desempeno"]["test"].startswith("pendiente")
    assert tec["parametros_inferencia"]["q_90"] > 0
    clin = vc.ejecutar(cfg, medir_latencia=False)
    assert "140" in clin["cortes_congelados"]
    assert clin["test"].startswith("pendiente")


def test_ejecutar_validez_con_test_no_reajusta(tmp_path) -> None:
    cfg = config_tmp(tmp_path, n_bootstrap=10)
    oof = predicciones_sinteticas(n_pacientes=80, split="mixto", semilla=1)
    test = predicciones_sinteticas(n_pacientes=40, split="test", semilla=2)
    escribir_entradas(cfg, oof, test)
    from src.evaluation.config_fase4 import cargar_oof

    sin_test = vc.cortes_por_umbral(
        cargar_oof(cfg, "3_ridge_nucleo"), (140.0, 130.0), vc.leer_costos(cfg.costos)
    )
    clin = vc.ejecutar(cfg, medir_latencia=False)
    assert clin["cortes_congelados"] == sin_test
    tec = vt.ejecutar(cfg)
    assert "cobertura_ventana" in tec["incertidumbre"]["test"]


def test_sensibilidad_costos_aplica_cortes_de_dev_sin_elegir() -> None:
    test = predicciones_sinteticas(n_pacientes=60, split="test", semilla=9)
    cortes_ref = {r: 120.0 + r for r in vc.COCIENTES_COSTO}
    filas = vc.sensibilidad_costos(test, 140.0, dict(vc.COSTOS_DEFAULT), cortes_ref=cortes_ref)
    for f in filas:
        assert f["corte_costo_min"] == cortes_ref[f["cociente_cfn_cfp"]]
        assert f["corte_origen"] == "dev (aplicado a test)"


def test_figura_decaimiento_acepta_formato_v2(tmp_path):
    from src.evaluation.validez_tecnica import figura_decaimiento
    tabla = [
        {"distancia": d, "n_ventanas": 73, "mae_solo_calibracion": 14.0 + d,
         "mae_ridge_calibrado_con_pat": 13.0 + d, "mae_lightgbm_calibrado_con_pat": 12.0 + d}
        for d in range(1, 6)
    ] + [{"distancia": 6, "n_ventanas": 2, "mae_solo_calibracion": 99.0,
          "mae_ridge_calibrado_con_pat": 99.0, "mae_lightgbm_calibrado_con_pat": 99.0}]
    ruta = figura_decaimiento({"tabla": tabla}, tmp_path / "dec.png")
    assert ruta.exists() and ruta.stat().st_size > 0
