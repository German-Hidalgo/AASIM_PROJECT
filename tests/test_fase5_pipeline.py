from __future__ import annotations

import subprocess

from synthetic_fase5 import config5_tmp

from src import ejecutar_fases as ef


def _ctx() -> ef.Contexto:
    return ef.Contexto(pulsedb=ef.RAIZ, n_por_fuente=1, k_ventanas=1, partes=1, semilla=1,
                       forzar=False, sin_latex=True, sin_pruebas=True)


def _subproceso_con(codigo: int):
    def _run(cmd, **_k):
        return subprocess.CompletedProcess(cmd, codigo)

    return _run


def test_listar_muestra_la_fase_5() -> None:
    txt = ef.listar()
    assert "Fase 5:" in txt
    for nombre in ("estratificacion", "go_no_go", "mitigacion", "monitoreo", "mantenimiento"):
        assert nombre in txt


def test_orden_de_la_fase_5() -> None:
    n = [p.nombre for p in ef.planificar([5], None)]
    assert n.index("go_no_go") > n.index("estratificacion")
    assert n.index("go_no_go") > n.index("clasificacion")
    assert n.index("mitigacion") > n.index("go_no_go")
    assert n[-1] == "informe"


def test_sin_resumen_fase4_falla(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ef, "RESUMEN_F4", tmp_path / "no_existe.json")
    assert ef.f5_estratificacion(_ctx()) == ef.FALLO
    assert ef.main(["--fase", "5", "--sin-latex"]) == 1


def test_parte_b_sin_firma_omitida_y_termina_en_0(monkeypatch) -> None:
    monkeypatch.setattr(ef.subprocess, "run", _subproceso_con(3))
    for f in (ef.f5_registro, ef.f5_simulacion, ef.f5_monitoreo, ef.f5_mantenimiento):
        assert f(_ctx()) == ef.OMITIDO
    assert ef.main(["--fase", "5", "--pasos", "registro,simulacion,monitoreo,mantenimiento", "--sin-latex"]) == 0


def test_codigo_4_es_ok_con_aviso(monkeypatch) -> None:
    monkeypatch.setattr(ef.subprocess, "run", _subproceso_con(4))
    assert ef.f5_monitoreo(_ctx()) == ef.OK_CON_AVISO


def test_f4_empaquetar_sigue_omitido_con_3(tmp_path, monkeypatch) -> None:
    oof = tmp_path / "oof.csv"
    oof.write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(ef, "OOF_F3", oof)
    monkeypatch.setattr(ef.subprocess, "run", _subproceso_con(3))
    assert ef.f4_empaquetar(_ctx()) == ef.OMITIDO


def test_tablas_sin_json_salen_pendiente(tmp_path) -> None:
    from src.fase5.tablas_latex_f5 import generar_todas

    cfg = config5_tmp(tmp_path)
    rutas = generar_todas(cfg)
    for r in rutas:
        if r.suffix == ".tex":
            assert "pendiente" in r.read_text(encoding="utf-8")
