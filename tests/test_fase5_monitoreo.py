from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest
from synthetic_fase5 import abt_con_dominios, empaquetar_sintetico

from src.evaluation import riesgos as ri
from src.mlops import monitoreo as mo
from src.serving import simulador_flujo as sf
from src.serving.inferencia import ModeloAASIM


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sandbox")
    abt = abt_con_dominios()
    d = empaquetar_sintetico(tmp / "modelos", abt)
    modelo = ModeloAASIM.cargar(d)
    ref = json.loads((d / "referencia_drift.json").read_text(encoding="utf-8"))
    val = abt[abt["split"] == "val"].reset_index(drop=True)
    train = abt[abt["split"] == "train"].reset_index(drop=True)
    ref_pred = mo.referencia_prediccion(modelo.predecir(train)["sbp_pred_mmhg"].to_numpy(float))
    return {"tmp": tmp, "modelo": modelo, "ref": ref, "val": val, "ref_pred": ref_pred}


_CONTADOR = itertools.count()


def _correr(sb, escenario: str, base: dict | None = None, umbrales: dict | None = None):
    d = sb["tmp"] / f"{escenario}_{next(_CONTADOR)}"
    v, e = sf.generar_escenario(sb["val"], sb["modelo"].columnas, escenario, semilla=1)
    sf.simular_en_proceso(sb["modelo"], v, e, d, lote=100)
    preds = mo.leer_jsonl(d / "predicciones.jsonl")
    etiq = mo.leer_jsonl(d / "etiquetas.jsonl")
    u = {**mo.UMBRALES_DEFAULT, "tamano_lote": 400, **(umbrales or {})}
    if base is None:
        ok = [p for p in preds if p["estado"] == "ok"]
        reales = {(x["id_opaco"], x["win_index"]): x["sbp_real"] for x in etiq}
        err = pd.DataFrame({"id": [p["id_opaco"] for p in ok],
                            "e": [abs(p["sbp_pred_mmhg"] - reales[(p["id_opaco"], p["win_index"])]) for p in ok]})
        base = {"mae_oof": float(err.groupby("id")["e"].mean().mean()), "q_90": 30.0, "corte": None}
    return mo.evaluar_monitoreo(preds, etiq, sb["ref"], sb["ref_pred"], u, base), base


def test_base_sin_alertas(sandbox) -> None:
    res, _ = _correr(sandbox, "base", umbrales={"tamano_lote": 1000})
    assert all(lo["nivel"] in ("ok", "aviso") for lo in res["lotes"])


def test_solo_vitaldb_alerta_de_psi(sandbox) -> None:
    res, _ = _correr(sandbox, "solo_vitaldb")
    assert any(a["indicador"] == "psi_entrada" and a["nivel"] == "alerta" for lo in res["lotes"] for a in lo["alertas"])


def test_calidad_baja_alerta_de_rechazo(sandbox) -> None:
    res, _ = _correr(sandbox, "calidad_baja")
    assert any(a["indicador"] == "tasa_rechazo" for lo in res["lotes"] for a in lo["alertas"])


def test_sesgo_de_etiqueta_es_critico(sandbox) -> None:
    _, base = _correr(sandbox, "base")
    res, _ = _correr(sandbox, "sesgo_etiqueta", base=base)
    assert any(lo["nivel"] == "critico" for lo in res["lotes"])
    assert any(a["indicador"] == "mae_paciente" for lo in res["lotes"] for a in lo["alertas"])


def test_lote_pequeno_es_insuficiente(sandbox) -> None:
    res, _ = _correr(sandbox, "calidad_baja", umbrales={"tamano_lote": 150})
    primero = res["lotes"][0]
    assert primero["estado"] == "insuficiente" and primero["alertas"] == []


def test_psi_con_cortes_de_si_mismo_es_cero() -> None:
    x = np.random.default_rng(0).normal(size=5000)
    cortes = ri.cortes_psi(x)
    props = np.histogram(x, cortes)[0] / x.size
    assert ri.psi_con_cortes(cortes, x, props) < 1e-9
    assert ri.psi_con_cortes(cortes, x) < 0.01


def test_psi_de_riesgos_y_de_monitoreo_es_identico() -> None:
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"feat_a": rng.normal(size=3000)})
    nuevo = rng.normal(0.4, 1.2, size=800)
    ref = ri.referencia_drift(train, ["feat_a"])
    cortes, props = mo.cortes_de_referencia(ref["features"]["feat_a"])
    assert ri.psi(train["feat_a"].to_numpy(), nuevo) == pytest.approx(ri.psi_con_cortes(cortes, nuevo, props), abs=1e-12)


def test_simulacion_no_contamina_el_monitoreo_real(sandbox, tmp_path) -> None:
    from datetime import UTC, datetime

    from synthetic_fase5 import config5_tmp

    from src.mlops import reentrenamiento as re_

    cfg = config5_tmp(tmp_path)
    dir_sim = cfg.monitoreo_dir / "simulacion"
    for k, esc in enumerate(sf.ESCENARIOS):
        v, e = sf.generar_escenario(sandbox["val"], sandbox["modelo"].columnas, esc, semilla=k)
        sf.simular_en_proceso(sandbox["modelo"], v, e, dir_sim, lote=100)
    _, base = _correr(sandbox, "base")
    val = mo.validar_simulacion(cfg, sandbox["ref"], sandbox["ref_pred"],
                                {**mo.UMBRALES_DEFAULT, "tamano_lote": 1000}, base)
    assert set(val["escenarios"]) == set(sf.ESCENARIOS)
    assert val["escenarios"]["sesgo_etiqueta"]["alerto"] is True
    alertas = cfg.monitoreo_dir / "alertas.jsonl"
    assert not alertas.exists() or alertas.read_text(encoding="utf-8") == ""
    assert not (cfg.monitoreo_dir / "predicciones.jsonl").exists()
    sol = re_.evaluar_disparadores(mo.leer_jsonl(alertas), "2026-11-01T00:00:00+00:00",
                                   ahora=datetime(2026, 11, 15, tzinfo=UTC))
    assert sol["recomendacion"] == "no_reentrenar"


def test_alertas_nuevas_no_duplica() -> None:
    previas = [{"version": "1.0.0", "lote": 0, "indicador": "tasa_rechazo"}]
    nuevas = [{"version": "1.0.0", "lote": 0, "indicador": "tasa_rechazo"},
              {"version": "1.0.0", "lote": 1, "indicador": "tasa_rechazo"}]
    assert mo.alertas_nuevas(nuevas, previas) == [nuevas[1]]
