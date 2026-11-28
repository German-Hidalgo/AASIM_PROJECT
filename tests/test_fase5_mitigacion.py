from __future__ import annotations

import json

import pandas as pd
from synthetic_fase5 import abt_sintetica, config5_tmp, empaquetar_sintetico

from src.fase5 import mitigacion as mi
from src.serving.inferencia import ModeloAASIM

RIESGOS = {"matriz_riesgos": [
    {"riesgo": "Uso diagnóstico", "categoria": "Regulatorio", "mitigacion": "declaración"},
    {"riesgo": "Cambio de dominio", "categoria": "Dominio", "mitigacion": "monitoreo PSI"},
    {"riesgo": "Reidentificación", "categoria": "Privacidad", "mitigacion": "SUBJ-xxxxx"},
]}
EST = {"estratos_problema": [
    {"conjunto": "test", "variable": "fuente", "estrato": "VitalDB (quirófano)", "mae": 12.0,
     "dif_vs_resto": 4.0, "p_holm": 0.01},
    {"conjunto": "test", "variable": "estrato_pas", "estrato": ">=140", "mae": 14.0,
     "dif_vs_resto": 5.0, "p_holm": 0.001},
]}


def test_cada_riesgo_y_estrato_tiene_accion_verificable() -> None:
    acciones, restricciones = mi.construir_plan(RIESGOS, EST, None, None)
    riesgos = {a.riesgo for a in acciones}
    for r in RIESGOS["matriz_riesgos"]:
        assert r["riesgo"] in riesgos
    de_estrato = [a for a in acciones if a.origen == "fase5.estrato"]
    assert len(de_estrato) == 2 and all(a.tipo == "restriccion_uso" for a in de_estrato)
    assert all(a.metrica_verificacion.strip() for a in acciones)
    assert restricciones == [{"campo": "source", "valor": "VitalDB", "efecto": "advertencia",
                              "motivo": de_estrato[0].id}]


def test_restriccion_en_inferencia_y_sin_restricciones_igual_que_fase4(tmp_path) -> None:
    abt = abt_sintetica()
    val = abt[abt["split"] == "val"].head(6).reset_index(drop=True)
    sin = ModeloAASIM.cargar(empaquetar_sintetico(tmp_path / "m1", abt))
    con = ModeloAASIM.cargar(empaquetar_sintetico(
        tmp_path / "m2", abt,
        extra_archivos={"restricciones_uso.json": {"restricciones": [
            {"campo": "source", "valor": "VitalDB", "efecto": "advertencia", "motivo": "MIT-03"}]}},
    ))
    out = con.predecir(val)
    vit = val["source"] == "VitalDB"
    assert (out["estado"] == "ok").all()
    assert out.loc[vit, "advertencia"].str.contains("restriccion_uso:MIT-03").all()
    assert not out.loc[~vit, "advertencia"].fillna("").str.contains("restriccion_uso").any()
    a = sin.predecir(val)
    sin.restricciones = []
    pd.testing.assert_frame_equal(a, sin.predecir(val))
    assert not a["advertencia"].fillna("").str.contains("restriccion_uso").any()


def test_sin_decision_firmada_no_se_crea_version(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    cfg.fase4.out_dir.mkdir(parents=True)
    (cfg.fase4.out_dir / "riesgos.json").write_text(json.dumps(RIESGOS), encoding="utf-8")
    cfg.preparar()
    (cfg.out_dir / "estratificacion.json").write_text(json.dumps(EST), encoding="utf-8")
    empaquetar_sintetico(cfg.fase4.modelos_dir, abt_sintetica())
    res = mi.ejecutar(cfg)
    assert res["version_con_restricciones"] is None
    assert sorted(p.name for p in cfg.fase4.modelos_dir.iterdir()) == ["1.0.0"]


def test_mitigacion_idempotente_crea_una_sola_version(tmp_path) -> None:
    from synthetic_fase5 import decision_firmada, escribir_abt

    cfg = config5_tmp(tmp_path)
    abt = abt_sintetica()
    escribir_abt(cfg.fase4, abt)
    cfg.fase4.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.fase4.out_dir / "riesgos.json").write_text(json.dumps(RIESGOS), encoding="utf-8")
    cfg.preparar()
    (cfg.out_dir / "estratificacion.json").write_text(json.dumps(EST), encoding="utf-8")
    empaquetar_sintetico(cfg.fase4.modelos_dir, abt)
    decision_firmada(cfg, "GO_CONDICIONAL")
    r1 = mi.ejecutar(cfg)
    assert r1["version_con_restricciones"] == "1.0.1"
    decision_firmada(cfg, "GO_CONDICIONAL")
    r2 = mi.ejecutar(cfg)
    assert r2["version_con_restricciones"] is None
    assert "ya trae estas restricciones" in r2["nota_version"]
    assert sorted(p.name for p in cfg.fase4.modelos_dir.iterdir() if p.is_dir()) == ["1.0.0", "1.0.1"]
    sellado = ModeloAASIM.cargar(cfg.fase4.modelos_dir / "1.0.1")
    assert sellado.restricciones == r1["restricciones"]
