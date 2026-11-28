from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from synthetic_fase5 import abt_sintetica, config5_tmp, decision_firmada, empaquetar_sintetico

from src.evaluation.registro import sha256_archivo
from src.mlops import linaje as li
from src.mlops import registro_modelos as rm

RAIZ = Path(__file__).resolve().parents[1]


def _oof(cfg) -> Path:
    cfg.fase4.oof.parent.mkdir(parents=True, exist_ok=True)
    cfg.fase4.oof.write_text("subject_id,y_true,y_pred\nSUBJ-00001,120,121\n", encoding="utf-8")
    t = time.time() - 100
    os.utime(cfg.fase4.oof, (t, t))
    return cfg.fase4.oof


def test_linaje_integro_y_roto(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    oof = _oof(cfg)
    empaquetar_sintetico(cfg.fase4.modelos_dir, abt_sintetica(), hash_datos=sha256_archivo(oof))
    lin = li.construir_linaje(cfg)
    assert lin["integro"], lin["problemas"]
    datos = bytearray(oof.read_bytes())
    datos[-2] ^= 0x01
    oof.write_bytes(bytes(datos))
    lin = li.construir_linaje(cfg)
    assert not lin["integro"]
    assert "predicciones_oof" in {p["eslabon"] for p in lin["problemas"]}


def test_promover_sin_decision_devuelve_3(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    r = rm.promover(cfg, "1.0.0", "prueba")
    assert r["codigo"] == 3
    assert not Path(cfg.registro_modelos).exists()


def _firmar_version(cfg, version: str) -> None:
    decision_firmada(cfg, "GO_CONDICIONAL")
    dec = json.loads(cfg.decision.read_text(encoding="utf-8"))
    man = cfg.fase4.modelos_dir / version / "manifiesto.json"
    assert dec["archivos_evidencia"]["manifiesto.json"] == sha256_archivo(man)


def test_promover_y_reemplazar(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    oof = _oof(cfg)
    abt = abt_sintetica()
    empaquetar_sintetico(cfg.fase4.modelos_dir, abt, "1.0.0", hash_datos=sha256_archivo(oof))
    _firmar_version(cfg, "1.0.0")
    assert rm.promover(cfg, "1.0.0", "go condicional")["codigo"] == 0
    assert rm.version_en_sandbox(cfg) == "1.0.0"
    empaquetar_sintetico(cfg.fase4.modelos_dir, abt, "1.0.1", hash_datos=sha256_archivo(oof))
    _firmar_version(cfg, "1.0.1")
    assert rm.promover(cfg, "1.0.1", "parche")["codigo"] == 0
    reg = rm.leer_registro(cfg)
    assert reg["versiones"]["1.0.0"]["etapa"] == "archivado"
    assert reg["versiones"]["1.0.1"]["etapa"] == "sandbox"
    assert rm.version_en_sandbox(cfg) == "1.0.1"


def test_escritura_interrumpida_no_corrompe(tmp_path, monkeypatch) -> None:
    cfg = config5_tmp(tmp_path)
    rm.guardar_registro_atomico(cfg, {"versiones": {"1.0.0": {"etapa": "candidato", "historial": []}}})
    antes = Path(cfg.registro_modelos).read_text(encoding="utf-8")

    def falla(*_a, **_k):
        raise OSError("caída simulada")

    monkeypatch.setattr(rm.os, "replace", falla)
    with pytest.raises(OSError):
        rm.guardar_registro_atomico(cfg, {"versiones": {}})
    assert Path(cfg.registro_modelos).read_text(encoding="utf-8") == antes
    assert json.loads(antes)["versiones"]["1.0.0"]["etapa"] == "candidato"


def test_ci_yml() -> None:
    texto = (RAIZ / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for clave in ("ruff check", "pytest", "escanear_ids"):
        assert clave in texto


def test_guarda_recalcula_la_evidencia(tmp_path) -> None:
    from src.fase5.config_fase5 import exigir_decision

    cfg = config5_tmp(tmp_path)
    decision_firmada(cfg, "GO_CONDICIONAL")
    assert exigir_decision(cfg)[0] is True
    (cfg.out_dir / "estratificacion.json").write_text('{"cambio": true}', encoding="utf-8")
    permitido, motivo, _ = exigir_decision(cfg)
    assert permitido is False and "evidencia cambió" in motivo
