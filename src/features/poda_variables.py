from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

UMBRAL_REDUNDANCIA: float = 0.95

_RUIDO = "ruido: |rho Spearman| con la PAS < 0.09"

COLUMNAS_PODADAS: dict[str, str] = {
    "feat_hrv_vlf_ms2": "constante: la banda VLF (< 0.04 Hz) no se resuelve en 10 s",
    "feat_ecg_picos_lpm": "duplicada de feat_hrv_mean_nn_ms (lpm x intervalo = 60 000)",
    "feat_ecg_n_picos": "duplicada de feat_hrv_mean_nn_ms (n latidos en 9 s)",
    "feat_ecg_intervalo_picos_media_ms": "duplicada de feat_hrv_mean_nn_ms",
    "feat_ppg_picos_lpm": "duplicada de feat_hrv_mean_nn_ms (lpm x intervalo = 60 000)",
    "feat_ppg_n_picos": "duplicada de feat_hrv_mean_nn_ms (n pulsos en 9 s)",
    "feat_ppg_intervalo_picos_media_ms": "duplicada de feat_hrv_mean_nn_ms",
    "feat_ppg_freq_mediana_hz": "duplicada de feat_hrv_mean_nn_ms (fundamental = FC)",
    "feat_ecg_cruces_cero": "duplicada de feat_ecg_cruces_cero_por_s (misma duración)",
    "feat_ppg_cruces_cero": "duplicada de feat_ecg_cruces_cero_por_s",
    "feat_ppg_cruces_cero_por_s": "duplicada de feat_ecg_cruces_cero_por_s",
    "feat_ecg_freq_mediana_hz": "duplicada de feat_ecg_freq_media_hz",
    "feat_ecg_amp_picos_media": "duplicada de feat_r_amplitude_mv",
    "feat_hrv_sd1_ms": "duplicada de feat_hrv_rmssd_ms (SD1 = RMSSD / sqrt(2))",
    "feat_hrv_sd2_ms": "duplicada de feat_hrv_sdnn_ms",
    "feat_ecg_intervalo_picos_sd_ms": "duplicada de feat_hrv_sdnn_ms",
    "feat_qtc_bazett_ms": "duplicada de feat_qtc_fridericia_ms",
    "feat_pat_pico_media_ms": "PAT antigua (ventana 0.10-0.60 s, latidos mal pareados): "
    "sustituida por feat_pat_pie_*",
    "feat_pat_pico_sd_ms": "PAT antigua: sustituida por feat_pat_pie_*",
    "feat_pat_pendiente_media_ms": "PAT antigua: sustituida por feat_pat_pie_*",
    "feat_pat_pendiente_sd_ms": "PAT antigua: sustituida por feat_pat_pie_*",
}

PREFIJOS_PODADOS: dict[str, str] = {
    "feat_wpd_": _RUIDO + " (paquetes wavelet, 33 columnas)",
    "feat_glcm_": _RUIDO + " (textura GLCM, 10 columnas)",
}


def motivo_poda(columna: str) -> str | None:
    if columna in COLUMNAS_PODADAS:
        return COLUMNAS_PODADAS[columna]
    for prefijo, motivo in PREFIJOS_PODADOS.items():
        if columna.startswith(prefijo):
            return motivo
    return None


def columnas_a_podar(columnas: Iterable[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in columnas:
        m = motivo_poda(str(c))
        if m is not None:
            out[str(c)] = m
    return out


def podar(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    eliminadas = columnas_a_podar(df.columns)
    return df.drop(columns=list(eliminadas)), eliminadas


def pares_redundantes(
    df: pd.DataFrame, umbral: float = UMBRAL_REDUNDANCIA
) -> list[dict[str, float | str]]:
    cols = sorted(c for c in df.columns if str(c).startswith("feat_"))
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    num = num.loc[:, num.nunique(dropna=True) > 1]
    rho = num.corr(method="spearman", min_periods=30).abs()
    arr = rho.to_numpy()
    nombres = list(rho.columns)
    pares: list[dict[str, float | str]] = []
    for i in range(len(nombres)):
        for j in range(i + 1, len(nombres)):
            v = arr[i, j]
            if np.isfinite(v) and v >= umbral:
                pares.append({"a": nombres[i], "b": nombres[j], "rho_abs": float(v)})
    return sorted(pares, key=lambda p: -float(p["rho_abs"]))
