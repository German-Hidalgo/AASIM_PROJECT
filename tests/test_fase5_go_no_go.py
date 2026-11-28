from __future__ import annotations

import json

import pytest
from synthetic_fase5 import config5_tmp, resumen_fase4_sintetico

from src.fase5 import go_no_go as gng


def _fila(criterio: str, color: str, bloqueante: bool) -> dict:
    return {"criterio": criterio, "color": color, "bloqueante": bloqueante, "valor": None, "fuente": "x"}


def test_bloqueante_rojo_es_no_go() -> None:
    filas = [_fila("a", "rojo", True), _fila("b", "verde", False)]
    assert gng.decidir(filas, True) == "NO_GO"


def test_bloqueante_pendiente_es_no_go() -> None:
    assert gng.decidir([_fila("a", "pendiente", True)], True) == "NO_GO"


def test_no_bloqueante_rojo_es_condicional() -> None:
    filas = [_fila("a", "verde", True), _fila("b", "rojo", False)]
    assert gng.decidir(filas, True) == "GO_CONDICIONAL"


def test_todo_verde_es_go() -> None:
    assert gng.decidir([_fila("a", "verde", True), _fila("b", "verde", False)], True) == "GO"


def test_clave_inexistente_da_error_claro(tmp_path) -> None:
    ruta = tmp_path / "r.json"
    ruta.write_text(json.dumps({"bloqueantes": ["no_existe"], "no_bloqueantes": []}), encoding="utf-8")
    with pytest.raises(gng.ReglasInvalidasError, match="no_existe"):
        gng.leer_reglas(ruta, {"mae_paciente_vs_dummy": {}})


def _firmar(cfg, hash_ev: str, decision: str) -> None:
    cfg.aprobacion.write_text(json.dumps({
        "hash_evidencia": hash_ev,
        "decision_aprobada": decision,
        "aprobado_por": [{"nombre": "A", "rol": r} for r in gng.ROLES_FIRMA],
        "fecha": "2026-11-15",
    }), encoding="utf-8")


def test_firma_con_hash_distinto_queda_en_propuesta(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    _firmar(cfg, "otro", "NO_GO")
    ver = gng.verificar_aprobacion(cfg, {"hash_evidencia": "abc", "decision_propuesta": "GO"})
    assert ver["estado"] == "PROPUESTA"


def test_firma_mas_restrictiva_es_decidido(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    _firmar(cfg, "abc", "GO_CONDICIONAL")
    ver = gng.verificar_aprobacion(cfg, {"hash_evidencia": "abc", "decision_propuesta": "GO"})
    assert ver["estado"] == "DECIDIDO" and ver["decision_final"] == "GO_CONDICIONAL"


def test_firma_que_sube_de_no_go_a_go_es_rechazada_y_main_da_2(tmp_path, monkeypatch) -> None:
    cfg = config5_tmp(tmp_path)
    resumen_fase4_sintetico(cfg)
    prop = gng.proponer_decision(cfg)
    assert prop["decision_propuesta"] == "NO_GO"
    _firmar(cfg, prop["hash_evidencia"], "GO")
    assert gng.verificar_aprobacion(cfg, prop)["estado"] == "RECHAZADO_FIRMA_INVALIDA"
    monkeypatch.setattr(gng, "ConfigFase5", lambda **_: cfg)
    assert gng.main([]) == 2


def test_cambiar_un_byte_de_la_evidencia_cambia_el_hash(tmp_path) -> None:
    cfg = config5_tmp(tmp_path)
    resumen_fase4_sintetico(cfg)
    cfg.preparar()
    (cfg.out_dir / "estratificacion.json").write_text('{"a": 1}', encoding="utf-8")
    h1 = gng.proponer_decision(cfg)["hash_evidencia"]
    (cfg.out_dir / "estratificacion.json").write_text('{"a": 2}', encoding="utf-8")
    assert gng.proponer_decision(cfg)["hash_evidencia"] != h1


def test_la_plantilla_no_se_sobrescribe(tmp_path) -> None:
    ruta = tmp_path / "aprob.json"
    assert gng.crear_plantilla_aprobacion(ruta) is True
    ruta.write_text('{"firmado": true}', encoding="utf-8")
    assert gng.crear_plantilla_aprobacion(ruta) is False
    assert json.loads(ruta.read_text(encoding="utf-8")) == {"firmado": True}
    nueva = tmp_path / "otra.json"
    gng.crear_plantilla_aprobacion(nueva)
    assert all(not f["nombre"] for f in json.loads(nueva.read_text(encoding="utf-8"))["aprobado_por"])
