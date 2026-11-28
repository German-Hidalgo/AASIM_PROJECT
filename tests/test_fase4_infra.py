from __future__ import annotations

import json

import numpy as np
import pandas as pd
from synthetic_fase4 import config_tmp, predicciones_sinteticas

from src.evaluation.estadistica import (
    bootstrap_por_paciente,
    bootstrap_por_ventana,
    metricas_regresion,
)
from src.evaluation.registro import hash_codigo, registrar_paso, sha256_archivo
from src.modeling.tracking import RegistroExperimento, leer_registros


def test_hash_codigo_estable_y_sensible_a_cambios(tmp_path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("y = 2\n")
    (tmp_path / "Pruebas_jupyter").mkdir()
    (tmp_path / "Pruebas_jupyter" / "c.py").write_text("z = 3\n")
    h1, h2 = hash_codigo(tmp_path), hash_codigo(tmp_path)
    assert h1 == h2
    (tmp_path / "Pruebas_jupyter" / "c.py").write_text("z = 4\n")
    assert hash_codigo(tmp_path) == h1
    (tmp_path / "sub" / "b.py").write_text("y = 3\n")
    assert hash_codigo(tmp_path) != h1


def test_bootstrap_un_solo_paciente_da_intervalo_degenerado() -> None:
    df = pd.DataFrame(
        {"subject_id": ["S1"] * 5, "y_true": [120.0, 121, 119, 122, 118], "y_pred": [125.0, 126, 124, 127, 123]}
    )
    ic = bootstrap_por_paciente(
        df, lambda d: {"mae": float((d.y_pred - d.y_true).abs().mean())}, n=50, semilla=1
    )
    est, li, ls = ic["mae"]
    assert est == li == ls == 5.0


def test_bootstrap_por_paciente_mas_ancho_con_correlacion_intra_paciente() -> None:
    df = predicciones_sinteticas(n_pacientes=60, ventanas=10, efecto_paciente=10.0, ruido=1.0, semilla=3)

    def sesgo(d: pd.DataFrame) -> dict[str, float]:
        return {"me": float((d.y_pred - d.y_true).mean())}

    pac = bootstrap_por_paciente(df, sesgo, n=200, semilla=0)["me"]
    ven = bootstrap_por_ventana(df, sesgo, n=200, semilla=0)["me"]
    assert (pac[2] - pac[1]) > 1.5 * (ven[2] - ven[1])


def test_leer_registros_tolera_lineas_viejas(tmp_path) -> None:
    vieja = {
        "id": "exp-1", "fecha": "2026-01-01T00:00:00", "version_abt": "1.0.0",
        "semilla": 1, "tarea": "regresion", "params": {}, "metricas": {"mae": 1.0}, "hash_codigo": "",
    }
    (tmp_path / "experimentos.jsonl").write_text(json.dumps(vieja) + "\n", encoding="utf-8")
    df = leer_registros(tmp_path)
    assert len(df) == 1 and df.loc[0, "id"] == "exp-1"
    reg = RegistroExperimento(**vieja)
    assert reg.fase == 3 and reg.artefactos == {}


def test_registrar_paso_escribe_fase_4_y_artefactos(tmp_path) -> None:
    cfg = config_tmp(tmp_path)
    art = tmp_path / "salida.json"
    art.write_text("{}", encoding="utf-8")
    ruta = registrar_paso(cfg, "prueba", {"mae": 1.5, "anidado": {"x": 2}}, {"p": 1}, [art], hash_datos="abc")
    linea = json.loads(ruta.read_text(encoding="utf-8").splitlines()[-1])
    assert linea["fase"] == 4 and linea["paso"] == "prueba"
    assert linea["metricas"]["anidado.x"] == 2.0
    assert sha256_archivo(art) in linea["artefactos"].values()
    assert "python" in linea["entorno"]


def test_metricas_regresion_basicas() -> None:
    m = metricas_regresion(np.array([100.0, 110, 120]), np.array([104.0, 110, 112]))
    assert np.isclose(m["mae"], 4.0)
    assert np.isclose(m["me_sesgo"], -4 / 3)
    assert np.isclose(m["pct_5"], 2 / 3)


def test_seleccion_por_defecto_queda_marcada_y_en_rojo(tmp_path) -> None:
    from synthetic_fase4 import escribir_entradas

    from src.evaluation.config_fase4 import (
        ORIGEN_ESCALERA,
        ORIGEN_POR_DEFECTO,
        escalon_seleccionado,
    )
    from src.evaluation.tablas_latex import construir_resumen

    cfg = config_tmp(tmp_path)
    escribir_entradas(cfg, predicciones_sinteticas(n_pacientes=20))
    assert escalon_seleccionado(cfg, con_origen=True) == ("3_ridge_nucleo", ORIGEN_ESCALERA)
    assert construir_resumen(cfg)["criterios"]["escalera_aprobo_modelo"]["color"] == "verde"

    esc = json.loads(cfg.escalera.read_text(encoding="utf-8"))
    esc["modelo_seleccionado"] = None
    cfg.escalera.write_text(json.dumps(esc), encoding="utf-8")
    assert escalon_seleccionado(cfg, con_origen=True) == ("3_ridge_nucleo", ORIGEN_POR_DEFECTO)
    assert construir_resumen(cfg)["criterios"]["escalera_aprobo_modelo"]["color"] == "rojo"
