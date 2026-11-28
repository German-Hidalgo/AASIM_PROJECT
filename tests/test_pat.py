from __future__ import annotations

import numpy as np
import pytest
import synthetic_ecg as se

from src.features.signal_features import (
    DESCARTE_INICIAL_S,
    PAT_SD_MAX_MS,
    TOLERANCIA_PAT_MS,
    VENTANA_PAT_PICO_LEGADO_S,
    VENTANA_PAT_S,
    detectar_picos_ppg,
    emparejar_r_pie,
    nombres_senal,
    pies_ppg,
    tiempo_llegada_pulso,
)

FS = 125.0
N_MUESTRAS = 1250
PAT_FISIOLOGICA_MS = 250.0
RETARDO_EQUIPO_MS = 450.0
PAT_TOTAL_MS = PAT_FISIOLOGICA_MS + RETARDO_EQUIPO_MS
SIGMA_S = 0.07


def _pulso(r_picos: np.ndarray, pie_ms: np.ndarray | float) -> np.ndarray:
    t = np.arange(N_MUESTRAS) / FS
    pies = np.broadcast_to(np.asarray(pie_ms, dtype=float), r_picos.shape)
    ppg = np.zeros(N_MUESTRAS)
    for ri, pie in zip(r_picos, pies, strict=True):
        centro = ri / FS + pie / 1e3 + SIGMA_S
        ppg += np.exp(-0.5 * ((t - centro) / SIGMA_S) ** 2)
    return 2.0 + ppg


def _latidos_esperados(r: np.ndarray, picos: np.ndarray, pie_ms: float) -> int:
    pico_teorico = r + (pie_ms / 1e3 + SIGMA_S) * FS
    con_pico = np.array(
        [picos.size > 0 and np.min(np.abs(picos - p)) <= 2 for p in pico_teorico]
    )
    return int(np.sum((r >= round(DESCARTE_INICIAL_S * FS)) & con_pico))


@pytest.fixture()
def senal_700ms() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rec = se.make_ecg(10.0, FS, 72.0, seed=7)
    r = np.asarray(rec.r_peaks, dtype=np.int64)
    ppg = _pulso(r, PAT_TOTAL_MS)
    return r, ppg, detectar_picos_ppg(ppg, FS)


def test_columnas_de_una_sola_familia_pat() -> None:
    pat = [n for n in nombres_senal() if n.startswith("feat_pat_")]
    assert pat == [
        "feat_pat_pie_media_ms",
        "feat_pat_pie_sd_ms",
        "feat_pat_n_latidos",
        "feat_pat_valida",
    ]
    assert VENTANA_PAT_S == (0.30, 1.20)


def test_pat_incluye_el_retardo_del_equipo(senal_700ms) -> None:
    r, ppg, picos = senal_700ms
    out = tiempo_llegada_pulso(r, picos, ppg, FS)
    esperados = _latidos_esperados(r, picos, PAT_TOTAL_MS)
    assert esperados >= 8
    assert out["feat_pat_pie_media_ms"] == pytest.approx(PAT_TOTAL_MS, abs=10.0)
    assert out["feat_pat_n_latidos"] == esperados
    assert out["feat_pat_pie_sd_ms"] <= PAT_SD_MAX_MS
    assert out["feat_pat_valida"] == 1.0


def test_ventana_antigua_documenta_el_bug(senal_700ms) -> None:
    r, ppg, picos = senal_700ms
    esperados = _latidos_esperados(r, picos, PAT_TOTAL_MS)
    viejo = tiempo_llegada_pulso(r, picos, ppg, FS, ventana_s=VENTANA_PAT_PICO_LEGADO_S)
    assert viejo["feat_pat_n_latidos"] < esperados
    assert viejo["feat_pat_valida"] == 0.0
    assert not abs(viejo["feat_pat_pie_media_ms"] - PAT_TOTAL_MS) <= 10.0


def test_pies_preceden_a_los_picos(senal_700ms) -> None:
    _, ppg, picos = senal_700ms
    pies = pies_ppg(ppg, picos, FS)
    assert pies.size == picos.size
    adelanto_ms = 1e3 * (np.sort(picos) - pies) / FS
    assert np.all(adelanto_ms > 0)
    assert np.median(adelanto_ms) == pytest.approx(1e3 * SIGMA_S, abs=10.0)


def test_emparejamiento_por_moda_uno_a_uno() -> None:
    r = np.arange(100, 1100, 100, dtype=np.int64)
    pies = r + 110
    pares = emparejar_r_pie(r, pies, FS)
    assert len(pares) == r.size
    assert all(p - ri == 110 for ri, p in pares)
    pies_usados = [p for _, p in pares]
    assert len(pies_usados) == len(set(pies_usados))


def test_emparejamiento_descarta_latidos_lejos_de_la_moda() -> None:
    r = np.arange(100, 1100, 100, dtype=np.int64)
    pies = r + 80
    pies[3] = r[3] + 80 + round(1.5 * TOLERANCIA_PAT_MS * FS / 1e3)
    pares = dict(emparejar_r_pie(r, pies, FS))
    assert int(r[3]) not in pares
    assert len(pares) == r.size - 1


def test_qc_marca_invalida_la_ventana_con_pat_inestable() -> None:
    r = np.arange(25, N_MUESTRAS, 100, dtype=np.int64)
    alterna = np.where(np.arange(r.size) % 2 == 0, 680.0, 700.0)
    ppg = _pulso(r, alterna)
    out = tiempo_llegada_pulso(r, detectar_picos_ppg(ppg, FS), ppg, FS, sd_max_ms=5.0)
    assert out["feat_pat_n_latidos"] >= 4
    assert out["feat_pat_valida"] == 0.0
    assert np.isnan(out["feat_pat_pie_media_ms"])
    assert np.isnan(out["feat_pat_pie_sd_ms"])


def _pat(retardo: float, rr_s: float = 0.8) -> dict[str, float]:
    r = np.arange(25, N_MUESTRAS, round(rr_s * FS), dtype=np.int64)
    ppg = _pulso(r, retardo)
    return tiempo_llegada_pulso(r, detectar_picos_ppg(ppg, FS), ppg, FS)


@pytest.mark.parametrize("retardo", [450.0, 600.0, 750.0, 900.0])
def test_pat_valida_con_retardo_de_equipo(retardo: float) -> None:
    o = _pat(retardo)
    assert o["feat_pat_valida"] == 1.0
    assert o["feat_pat_n_latidos"] >= 8
    assert o["feat_pat_pie_sd_ms"] <= 10.0


def test_pat_sigue_los_cambios_de_retardo() -> None:
    d = _pat(750.0)["feat_pat_pie_media_ms"] - _pat(450.0)["feat_pat_pie_media_ms"]
    assert d == pytest.approx(300.0, abs=10.0)


def test_retardo_mayor_que_rr_no_toma_el_latido_anterior() -> None:
    o = _pat(900.0, rr_s=0.8)
    assert o["feat_pat_pie_media_ms"] > 850.0


def test_qc_pocos_latidos() -> None:
    r = np.array([200, 300, 400], dtype=np.int64)
    ppg = _pulso(r, PAT_TOTAL_MS)
    out = tiempo_llegada_pulso(r, detectar_picos_ppg(ppg, FS), ppg, FS)
    assert out["feat_pat_n_latidos"] < 4
    assert out["feat_pat_valida"] == 0.0
    assert np.isnan(out["feat_pat_pie_media_ms"])
