from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from synthetic_fase5 import CORTES, config5_tmp, parametros_fase4

from src.fase5.config_fase5 import EntradaFaltanteError, cargar_parametros_congelados

RAIZ = Path(__file__).resolve().parents[1]


def _artefacto_falso(cfg, version: str, cortes: dict) -> None:
    d = cfg.fase4.modelos_dir / version
    d.mkdir(parents=True)
    (d / "manifiesto.json").write_text("{}", encoding="utf-8")
    (d / "parametros_inferencia.json").write_text(
        json.dumps({"q_90": 15.0, "sigma_residuos": 8.0, "cortes_decision": cortes}), encoding="utf-8"
    )


def test_prefiere_el_artefacto(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    parametros_fase4(cfg, q_90=12.0)
    _artefacto_falso(cfg, "1.0.0", CORTES)
    par = cargar_parametros_congelados(cfg)
    assert par["q_90"] == 15.0
    assert par["fuente"] == "artefacto 1.0.0"
    assert par["discrepancia_parametros"] is False


def test_cae_a_la_fase_4(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    parametros_fase4(cfg, q_90=12.0)
    par = cargar_parametros_congelados(cfg)
    assert par["q_90"] == 12.0 and par["fuente"].startswith("fase4")


def test_marca_discrepancia(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    parametros_fase4(cfg)
    _artefacto_falso(cfg, "1.0.0", {"140": {"youden": 1.0, "sens_090": 2.0, "costo_min": 3.0}})
    assert cargar_parametros_congelados(cfg)["discrepancia_parametros"] is True


def test_sin_fuentes_lanza(tmp_path) -> None:
    with pytest.raises(EntradaFaltanteError):
        cargar_parametros_congelados(config5_tmp(tmp_path))


def test_registrar_paso_con_fase_5(tmp_path) -> None:
    from src.evaluation.registro import registrar_paso

    cfg = config5_tmp(tmp_path)
    ruta = registrar_paso(cfg.fase4, "prueba", {"x": 1.0}, {}, [], fase=5)
    assert json.loads(ruta.read_text(encoding="utf-8").splitlines()[-1])["fase"] == 5
    ruta = registrar_paso(cfg.fase4, "prueba4", {}, {}, [])
    assert json.loads(ruta.read_text(encoding="utf-8").splitlines()[-1])["fase"] == 4


def test_fase5_y_mlops_no_reajustan_nada_con_test() -> None:
    prohibidos = ("ajustar_escalon", "elegir_cortes", "cortes_por_umbral", "parametros_incertidumbre")
    patron = re.compile(r"\b(" + "|".join(prohibidos) + r")\b")
    hallazgos = []
    for carpeta in ("src/fase5", "src/mlops"):
        for f in sorted((RAIZ / carpeta).glob("*.py")):
            if patron.search(f.read_text(encoding="utf-8")):
                hallazgos.append(f.name)
    assert hallazgos == []
