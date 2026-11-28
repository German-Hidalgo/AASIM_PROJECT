from __future__ import annotations

import numpy as np
import pytest

from src.features.embeddings_papagei import cargar_modelo, preprocesar


def test_preprocesar_devuelve_float32_con_la_misma_forma() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(1250) / 125.0
    x = np.vstack([np.sin(2 * np.pi * 1.2 * t) + 0.1 * rng.normal(size=1250) for _ in range(3)])
    y = preprocesar(x)
    assert y.dtype == np.float32 and y.shape == x.shape
    assert np.all(np.isfinite(y))
    y1 = preprocesar(x[0])
    assert y1.dtype == np.float32 and y1.shape == (1250,)
    np.testing.assert_allclose(y1, y[0], rtol=1e-5, atol=1e-6)


def test_preprocesar_rechaza_no_finitos() -> None:
    x = np.ones((1, 1250))
    x[0, 10] = np.nan
    with pytest.raises(ValueError, match="no finitos"):
        preprocesar(x)


def test_repo_inexistente_da_error_claro(tmp_path) -> None:
    pytest.importorskip("torch")
    with pytest.raises(FileNotFoundError, match="repo de PaPaGei"):
        cargar_modelo(repo=tmp_path / "no_existe", pesos=tmp_path / "no_existe.pt")
