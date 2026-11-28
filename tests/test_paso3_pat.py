from __future__ import annotations

import numpy as np
import pytest
import synthetic_ecg as se

from src.features.secuencias_latidos import secuencias_de_latidos
from src.features.signal_features import (
    COMPENSAR_RETARDO_FILTRO,
    RANGO_PAT_FISIOLOGICO_MS,
    detectar_picos_ppg,
    filtrar_ppg,
    retardo_grupo_filtros_ms,
    tiempo_llegada_pulso,
)
from src.features.verificacion_pat import (
    auditar_coleccion_ventanas,
)
from src.preprocessing.filters import FilterConfig, apply_filter_chain
from src.sqi.quality_assessment import pan_tompkins_detector

FS = 125.0
N_MUESTRAS = 1250


def _generar_par_sintetico(
    pat_real_ms: float = 230.0,
    hr_bpm: float = 75.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rec = se.make_ecg(10.0, FS, hr_bpm, seed=seed)
    ecg = se.contaminate(rec.ecg_mv, FS, seed=seed + 1, mains_hz=60.0, mains_amp=0.02)
    t = np.arange(N_MUESTRAS) / FS
    ppg = np.zeros(N_MUESTRAS)
    picos_ppg_ref = []

    for r in rec.r_peaks:
        c = r / FS + pat_real_ms / 1e3
        ppg += np.exp(-0.5 * ((t - c) / 0.07) ** 2)
        ppg += 0.35 * np.exp(-0.5 * ((t - c - 0.28) / 0.06) ** 2)
        idx_pico = round(c * FS)
        if 0 <= idx_pico < N_MUESTRAS:
            picos_ppg_ref.append(idx_pico)

    ppg = 2.0 + ppg + rng.normal(0.0, 0.005, N_MUESTRAS)
    return ecg, ppg, np.asarray(picos_ppg_ref, dtype=np.int64)


def test_retardo_grupo_filtros_rango() -> None:
    dt_ms = retardo_grupo_filtros_ms(FS, frecuencia_hz=1.25)
    assert 20.0 <= dt_ms <= 35.0


def test_retardo_grupo_varia_con_la_frecuencia() -> None:
    dt_baja = retardo_grupo_filtros_ms(FS, frecuencia_hz=0.8)
    dt_alta = retardo_grupo_filtros_ms(FS, frecuencia_hz=2.0)
    assert abs(dt_baja - dt_alta) > 10.0


def test_sin_compensacion_por_defecto_y_compensar_resta_el_retardo() -> None:
    assert COMPENSAR_RETARDO_FILTRO is False
    ecg, ppg, _ = _generar_par_sintetico(pat_real_ms=670.0, hr_bpm=75.0, seed=10)

    filt_ecg = apply_filter_chain(ecg, FilterConfig(FS)).signal
    r_picos = pan_tompkins_detector(filt_ecg, FS)
    ppg_f = filtrar_ppg(ppg, FS)
    picos_ppg = detectar_picos_ppg(ppg_f, FS)

    pat_def = tiempo_llegada_pulso(r_picos, picos_ppg, ppg_f, FS)
    pat_comp = tiempo_llegada_pulso(
        r_picos, picos_ppg, ppg_f, FS, compensar_retardo_filtro=True
    )

    assert pat_def["feat_pat_valida"] == 1.0
    assert pat_comp["feat_pat_pie_media_ms"] == pytest.approx(
        pat_def["feat_pat_pie_media_ms"] - retardo_grupo_filtros_ms(FS), abs=0.5
    )


def test_criterio_pat_fisiologico_y_f1_picos() -> None:
    ecgs, ppgs, refs = [], [], []
    pats_reales = [190.0, 220.0, 250.0, 280.0, 310.0, 240.0]
    for i, pat in enumerate(pats_reales):
        e, p, r = _generar_par_sintetico(pat_real_ms=pat, hr_bpm=72.0 + i * 2, seed=100 + i)
        ecgs.append(e)
        ppgs.append(p)
        refs.append(r)

    resumen = auditar_coleccion_ventanas(
        ecgs, ppgs, fs=FS, ppg_refs=refs
    )

    assert resumen.cumple_criterio is True
    assert resumen.fraccion_fisiologica >= 0.90
    assert resumen.concordancia_picos_f1 >= 0.90
    assert RANGO_PAT_FISIOLOGICO_MS[0] <= resumen.pat_pico_mediana_ms <= RANGO_PAT_FISIOLOGICO_MS[1]


def test_secuencias_latidos_pat_fisiologico() -> None:
    ecg, ppg, _ = _generar_par_sintetico(pat_real_ms=250.0, hr_bpm=75.0, seed=5)
    sec = secuencias_de_latidos(ecg, ppg, fs=FS)

    assert sec.ndim == 2
    assert sec.shape[0] >= 5
    pats_latidos = sec[:, 1]
    validos = pats_latidos[np.isfinite(pats_latidos)]
    assert validos.size > 0
    assert 180.0 <= np.mean(validos) <= 320.0
