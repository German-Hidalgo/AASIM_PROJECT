from __future__ import annotations

from datetime import UTC, datetime

from synthetic_fase5 import config5_tmp

from src.mlops import reentrenamiento as re_

AHORA = datetime(2026, 11, 15, tzinfo=UTC)
RECIENTE = "2026-11-01T00:00:00+00:00"


def test_alerta_critica_recomienda_reentrenar() -> None:
    sol = re_.evaluar_disparadores([{"nivel": "critico", "indicador": "mae_paciente", "lote": 0}], RECIENTE, ahora=AHORA)
    assert sol["recomendacion"] == "reentrenar"


def test_sin_disparadores_no_reentrenar() -> None:
    sol = re_.evaluar_disparadores([], RECIENTE, n_pacientes_nuevos=10, n_pacientes_train=500, ahora=AHORA)
    assert sol["recomendacion"] == "no_reentrenar" and sol["disparadores"] == []


def test_drift_sostenido_y_plazo_vencido() -> None:
    alertas = [{"nivel": "alerta", "indicador": "psi_entrada", "lote": k} for k in (2, 3, 4)]
    sol = re_.evaluar_disparadores(alertas, "2026-01-01T00:00:00+00:00", ahora=AHORA)
    nombres = {d["disparador"] for d in sol["disparadores"]}
    assert {"drift_sostenido", "plazo_vencido"} <= nombres


def _info(version: str, test_hash: str, **kw) -> dict:
    return {"version": version, "test_data_hash": test_hash, "estado_decision": "DECIDIDO",
            "fase4_completa": True, "linaje_integro": True, "estratos_mae": {}, **kw}


def test_test_repetido_viola_r4() -> None:
    r = re_.verificar_politica_reentrenamiento(_info("1.1.0", "T1"), _info("1.0.0", "T1"))
    assert not r["cumple"] and any("R4" in m for m in r["motivos"])


def test_version_parche_falla() -> None:
    r = re_.verificar_politica_reentrenamiento(_info("1.0.1", "T2"), _info("1.0.0", "T1"))
    assert not r["cumple"] and any("PARCHE" in m for m in r["motivos"])


def test_politica_cumplida_y_estrato_que_empeora() -> None:
    assert re_.verificar_politica_reentrenamiento(_info("1.1.0", "T2"), _info("1.0.0", "T1"))["cumple"]
    nueva = _info("1.1.0", "T2", estratos_mae={"fuente|VitalDB (quirófano)": 14.0})
    anterior = _info("1.0.0", "T1", estratos_mae={"fuente|VitalDB (quirófano)": 10.0})
    assert not re_.verificar_politica_reentrenamiento(nueva, anterior)["cumple"]


def test_auditoria_verde_y_falla_con_id(tmp_path, monkeypatch) -> None:
    cfg = config5_tmp(tmp_path)
    verde = {"ok": True, "detalle": "ok"}
    for nombre in ("item_linaje", "item_tabla_restringida", "item_firma"):
        monkeypatch.setattr(re_, nombre, lambda _cfg, v=verde: v)
    aud = re_.auditoria(cfg)
    assert aud["todo_verde"], aud
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "fuga.csv").write_text("id\np012345\n", encoding="utf-8")
    aud = re_.auditoria(cfg)
    assert aud["items"]["2_escaneo_ids_cero"]["color"] == "rojo"
    assert not aud["todo_verde"]
    r1, r2 = re_.guardar_auditoria(cfg, aud), re_.guardar_auditoria(cfg, aud)
    assert r1 != r2 and r1.exists() and r2.exists()
