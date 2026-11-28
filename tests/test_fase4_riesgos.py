from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import riesgos as ri


def test_escaner_detecta_id_original(tmp_path) -> None:
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "tabla.csv").write_text("subject_id,y\np012345,120\n", encoding="utf-8")
    (tmp_path / "results" / "limpio.csv").write_text("subject_id,y\nSUBJ-00001,120\n", encoding="utf-8")
    (tmp_path / "results" / "figura.svg").write_text('<clipPath id="p0123456789a">', encoding="utf-8")
    hall = ri.escanear_ids(raices=("results",), raiz=tmp_path)
    assert hall == ["results/tabla.csv"]


def test_psi_identico_y_desplazado() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    assert ri.psi(x, x) < 1e-6
    assert ri.psi(x, x + 1.5) > 0.25


def test_referencia_drift() -> None:
    df = pd.DataFrame({"feat_a": np.arange(100.0), "feat_b": np.r_[np.full(99, 1.0), np.nan]})
    ref = ri.referencia_drift(df, ["feat_a", "feat_b"])
    assert len(ref["features"]["feat_a"]["cuantiles"]) == 11
    assert ref["features"]["feat_b"]["n"] == 99


def test_k_anonimato_cuenta_combinaciones_pequenas() -> None:
    df = pd.DataFrame({
        "subject_id": [f"S{i}" for i in range(12)],
        "biological_sex": ["M"] * 10 + ["F"] * 2,
        "age": [50.0] * 12,
        "source": ["MIMIC"] * 12,
    })
    k = ri.k_anonimato(df)
    assert k["combinaciones_menores_k"] == 1


def test_no_hay_allow_pickle_en_src() -> None:
    assert ri.buscar_allow_pickle() == []
