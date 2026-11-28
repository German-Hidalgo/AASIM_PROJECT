from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.poda_variables import (
    UMBRAL_REDUNDANCIA,
    columnas_a_podar,
    pares_redundantes,
    podar,
)

RAIZ = Path(__file__).resolve().parents[1]
ABT_DIR = RAIZ / "data" / "processed" / "pulsedb_abt"


def test_poda_elimina_familias_y_duplicadas() -> None:
    cols = [
        "feat_wpd_e_00",
        "feat_glcm_t_asm",
        "feat_hrv_vlf_ms2",
        "feat_ecg_picos_lpm",
        "feat_hrv_mean_nn_ms",
        "feat_pat_pico_media_ms",
        "feat_pat_pie_media_ms",
        "feat_qtc_bazett_ms",
        "feat_qtc_fridericia_ms",
    ]
    eliminadas = columnas_a_podar(cols)
    assert set(eliminadas) == {
        "feat_wpd_e_00",
        "feat_glcm_t_asm",
        "feat_hrv_vlf_ms2",
        "feat_ecg_picos_lpm",
        "feat_pat_pico_media_ms",
        "feat_qtc_bazett_ms",
    }
    assert all(eliminadas.values())
    df, _ = podar(pd.DataFrame(columns=["subject_id", *cols]))
    assert list(df.columns) == [
        "subject_id",
        "feat_hrv_mean_nn_ms",
        "feat_pat_pie_media_ms",
        "feat_qtc_fridericia_ms",
    ]


def test_pares_redundantes_detecta_inversa() -> None:
    rng = np.random.default_rng(0)
    nn = rng.uniform(600, 1100, 300)
    df = pd.DataFrame(
        {
            "feat_hrv_mean_nn_ms": nn,
            "feat_ecg_picos_lpm": 60_000.0 / nn,
            "feat_ruido": rng.normal(size=300),
            "feat_constante": 1.0,
        }
    )
    pares = pares_redundantes(df)
    assert len(pares) == 1
    assert {pares[0]["a"], pares[0]["b"]} == {"feat_hrv_mean_nn_ms", "feat_ecg_picos_lpm"}


def _abt_vigente() -> tuple[pd.DataFrame, dict]:
    manifiesto = ABT_DIR / "abt_manifest.json"
    if not manifiesto.exists():
        pytest.skip("No hay ABT real en data/processed/pulsedb_abt")
    man = json.loads(manifiesto.read_text(encoding="utf-8"))
    version = tuple(int(x) for x in str(man["version"]).split("."))
    if version < (1, 2, 0):
        pytest.skip(f"ABT vigente v{man['version']} (< 1.2.0): corra src.modeling.regenerar_abt")
    archivo = ABT_DIR / man["archivo"]
    if not archivo.exists():
        pytest.skip(f"Falta {archivo}")
    return pd.read_csv(archivo), man


def test_abt_real_sin_parejas_redundantes() -> None:
    abt, _ = _abt_vigente()
    dev = abt[abt["split"].isin(["train", "val"])]
    pares = pares_redundantes(dev, UMBRAL_REDUNDANCIA)
    assert not pares, (
        f"{len(pares)} pareja(s) feat_* con |Spearman| >= {UMBRAL_REDUNDANCIA}: "
        + "; ".join(f"{p['a']} ~ {p['b']} ({p['rho_abs']:.3f})" for p in pares[:10])
    )


def test_abt_real_numero_de_variables() -> None:
    abt, man = _abt_vigente()
    feats = [c for c in abt.columns if c.startswith("feat_")]
    senal = [c for c in feats if not c.startswith("feat_demo_")]
    assert 34 <= len(senal) <= 36, f"{len(senal)} columnas feat_* de señal"
    assert {"feat_pat_pie_media_ms", "feat_pat_pie_sd_ms", "feat_pat_valida"} <= set(feats)
    assert not any(c.startswith(("feat_wpd_", "feat_glcm_", "feat_pat_pico")) for c in feats)
    man_poda = man
    origen = man.get("procedencia", {}).get("version_origen")
    if not man.get("columnas_eliminadas") and origen:
        ruta_origen = ABT_DIR / f"abt_manifest_v{origen}.json"
        if ruta_origen.exists():
            man_poda = json.loads(ruta_origen.read_text(encoding="utf-8"))
    assert man_poda.get("columnas_eliminadas"), "el manifiesto debe listar lo eliminado y por qué"
