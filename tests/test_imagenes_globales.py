from __future__ import annotations

import os

from src import ejecutar_fases as ef
from src.reports import imagenes_globales as ig


def test_recolecta_por_fase_y_marca_desactualizadas(tmp_path, monkeypatch) -> None:
    figs = tmp_path / "figures" / "pulsedb"
    figs.mkdir(parents=True)
    vieja = figs / "vieja.png"
    vieja.write_bytes(b"x")
    os.utime(vieja, (1000, 1000))
    fase3 = tmp_path / "results" / "modeling" / "fase3" / "figuras"
    fase3.mkdir(parents=True)
    (fase3 / "roc.png").write_bytes(b"y")
    (fase3.parent / "ablation.csv").write_text(
        "modelo,mae\nRidge,12.5\nLGBM,11.9\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        ig,
        "FUENTES",
        (
            ("fase2_datos", tmp_path / "figures", True, True),
            ("fase3_modelado", tmp_path / "results" / "modeling" / "fase3", True, True),
        ),
    )
    destino = tmp_path / "results" / "imagenes_globales"
    inv = ig.recolectar(destino, desde=2000)
    assert {i["archivo"] for i in inv} == {
        "pulsedb__vieja.png",
        "figuras__roc.png",
        "tablas/ablation.png",
    }
    assert (destino / "fase3_modelado" / "tablas" / "ablation.csv").exists()
    assert (destino / "fase3_modelado" / "tablas" / "ablation.png").stat().st_size > 0
    assert (destino / "fase3_modelado" / "figuras__roc.png").exists()
    assert [i["archivo"] for i in inv if i["desactualizada"]] == ["pulsedb__vieja.png"]
    indice = ig.escribir_indice(inv, destino, 2000)
    assert "DESACTUALIZADA" in indice.read_text(encoding="utf-8")


def test_pasos_nuevos_en_el_pipeline() -> None:
    f2 = [p.nombre for p in ef.planificar([2], None)]
    assert f2.index("auditoria_compuerta") > f2.index("dqr")
    f5 = [p.nombre for p in ef.planificar([5], None)]
    assert f5[-2:] == ["imagenes_globales", "informe"]
    f3 = [p.nombre for p in ef.planificar([3], None)]
    assert f3.index("calibrado_hta") == f3.index("calibrado") + 1
