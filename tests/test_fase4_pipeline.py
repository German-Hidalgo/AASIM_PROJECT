from __future__ import annotations

from src import ejecutar_fases as ef


def test_listar_muestra_la_fase_4() -> None:
    txt = ef.listar()
    assert "Fase 4:" in txt
    for nombre in ("reporte_exp", "validez_tec", "validez_clin", "empaquetar", "explicabilidad", "riesgos"):
        assert nombre in txt


def test_orden_empaquetar_despues_de_validez() -> None:
    nombres = [p.nombre for p in ef.planificar([4], None)]
    assert nombres.index("empaquetar") > nombres.index("validez_tec")
    assert nombres.index("empaquetar") > nombres.index("validez_clin")
    assert nombres[-1] == "informe"


def test_fase_4_sin_oof_falla(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ef, "OOF_F3", tmp_path / "no_existe.csv")
    assert ef.main(["--fase", "4", "--sin-latex"]) == 1


def test_cierre_no_corre_sin_pedirlo() -> None:
    ctx = ef.Contexto(
        pulsedb=ef.RAIZ, n_por_fuente=1, k_ventanas=1, partes=1, semilla=1,
        forzar=False, sin_latex=True, sin_pruebas=True,
    )
    assert ef.f3_cierre(ctx) == ef.OMITIDO


def test_empaquetar_sin_modelo_aprobado_devuelve_3(tmp_path, monkeypatch) -> None:
    import json

    from synthetic_fase4 import config_tmp, escribir_entradas, predicciones_sinteticas

    import src.evaluation.config_fase4 as c4
    from src.serving import empaquetar as emp

    cfg = config_tmp(tmp_path)
    escribir_entradas(cfg, predicciones_sinteticas(n_pacientes=20))
    esc = json.loads(cfg.escalera.read_text(encoding="utf-8"))
    esc["modelo_seleccionado"] = None
    cfg.escalera.write_text(json.dumps(esc), encoding="utf-8")
    monkeypatch.setattr(c4, "ConfigFase4", lambda **_: cfg)
    assert emp.main([]) == emp.SIN_MODELO_APROBADO == ef.CODIGO_SIN_MODELO_APROBADO
    assert not cfg.modelos_dir.exists()
