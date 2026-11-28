from __future__ import annotations

import http.client
import json
import threading

import pytest
from synthetic_fase5 import abt_sintetica, empaquetar_sintetico

from src.serving import servidor as sv
from src.serving import simulador_flujo as sf
from src.serving.inferencia import ModeloAASIM


@pytest.fixture()
def entorno(tmp_path):
    abt = abt_sintetica()
    d = empaquetar_sintetico(tmp_path / "modelos", abt)
    srv = sv.crear_servidor(d, puerto=0, dir_monitoreo=tmp_path / "monitoreo", decision="GO_CONDICIONAL")
    hilo = threading.Thread(target=srv.serve_forever, daemon=True)
    hilo.start()
    yield srv, abt, d, tmp_path
    srv.shutdown()
    srv.server_close()


def _peticion(srv, metodo: str, ruta: str, cuerpo: bytes | None = None, cabeceras: dict | None = None):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c.request(metodo, ruta, body=cuerpo, headers=cabeceras or {})
    r = c.getresponse()
    datos = r.read()
    c.close()
    return r.status, datos


def _ventanas(abt, n: int) -> list[dict]:
    val = abt[abt["split"] == "val"].head(n)
    cols = ["feat_pat_pico_media_ms", "feat_pat_pendiente_media_ms", "feat_ecg_picos_lpm",
            "feat_ppg_curtosis", "feat_ecg_rms", "quality_flag"]
    return [{c: (int(v) if c == "quality_flag" else float(v)) for c, v in f.items()} for f in val[cols].to_dict("records")]


def test_salud_y_escucha_solo_local(entorno) -> None:
    srv, *_ = entorno
    assert srv.server_address[0] == "127.0.0.1"
    status, datos = _peticion(srv, "GET", "/salud")
    assert status == 200 and json.loads(datos)["estado"] == "ok"


def test_predecir_dos_ventanas_validas(entorno) -> None:
    srv, abt, d, _ = entorno
    cuerpo = json.dumps({"ventanas": _ventanas(abt, 2)}).encode()
    status, datos = _peticion(srv, "POST", "/predecir", cuerpo, {"Content-Type": "application/json"})
    assert status == 200
    preds = json.loads(datos)["predicciones"]
    assert len(preds) == 2
    modelo = ModeloAASIM.cargar(d)
    for p in preds:
        assert list(modelo._val_salida.iter_errors(p)) == []


def test_json_invalido_400_y_cuerpo_grande_413(entorno) -> None:
    srv, *_ = entorno
    assert _peticion(srv, "POST", "/predecir", b"{no es json")[0] == 400
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c.putrequest("POST", "/predecir")
    c.putheader("Content-Length", str(3 * 1024 * 1024))
    c.endheaders()
    assert c.getresponse().status == 413
    c.close()


def test_id_original_se_rechaza_y_no_se_registra(entorno) -> None:
    srv, abt, _, tmp = entorno
    v = _ventanas(abt, 2)
    v[0]["nota"] = "paciente p012345"
    status, datos = _peticion(srv, "POST", "/predecir", json.dumps({"ventanas": v}).encode())
    preds = json.loads(datos)["predicciones"]
    assert preds[0]["estado"] == "rechazada" and preds[0]["motivo_rechazo"] == "id_no_anonimizado"
    assert preds[1]["estado"] == "ok"
    log = (tmp / "monitoreo" / "predicciones.jsonl").read_text(encoding="utf-8")
    assert "p012345" not in log


def test_registro_concurrente_produce_json_valido(tmp_path) -> None:
    reg = sv.RegistroPredicciones(tmp_path / "p.jsonl")

    def escribir(k: int) -> None:
        for i in range(50):
            reg.escribir([{"hilo": k, "i": i, "texto": "x" * 200}])

    hilos = [threading.Thread(target=escribir, args=(k,)) for k in range(4)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    lineas = (tmp_path / "p.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 200
    assert all(isinstance(json.loads(x), dict) for x in lineas)


def test_simulador_en_proceso_escenario_base(tmp_path) -> None:
    abt = abt_sintetica()
    modelo = ModeloAASIM.cargar(empaquetar_sintetico(tmp_path / "modelos", abt))
    val = abt[abt["split"] == "val"]
    ventanas, etiquetas = sf.generar_escenario(val, modelo.columnas, "base", semilla=0)
    n = sf.simular_en_proceso(modelo, ventanas, etiquetas, tmp_path / "mon", lote=25)
    lineas = (tmp_path / "mon" / "predicciones.jsonl").read_text(encoding="utf-8").splitlines()
    assert n == len(val) == len(lineas)
    assert all("subject_id" not in json.loads(x) for x in lineas)
    assert len((tmp_path / "mon" / "etiquetas.jsonl").read_text(encoding="utf-8").splitlines()) == n
