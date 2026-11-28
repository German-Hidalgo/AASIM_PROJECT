from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import signal, stats

from src.preprocessing.filters import FilterMode, assert_causal_for_inference

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

BANDA_PPG_HZ: tuple[float, float] = (0.5, 8.0)
BANDA_ESPECTRAL_HZ: dict[str, tuple[float, float]] = {
    "ecg": (0.5, 40.0),
    "ppg": (0.5, 8.0),
}
DESCARTE_INICIAL_S: float = 1.0
VENTANA_PAT_S: tuple[float, float] = (0.30, 1.20)
BIN_MODA_PAT_MS: float = 8.0
TOLERANCIA_PAT_MS: float = 60.0
VENTANA_PAT_PICO_LEGADO_S: tuple[float, float] = (0.10, 0.60)
BUSQUEDA_PIE_S: float = 0.4
PAT_MIN_LATIDOS: int = 4
PAT_SD_MAX_MS: float = 30.0
RANGO_PAT_FISIOLOGICO_MS: tuple[float, float] = (150.0, 400.0)
COMPENSAR_RETARDO_FILTRO: bool = False


def retardo_grupo_filtros_ms(
    fs: float,
    frecuencia_hz: float = 1.25,
    banda_ppg_hz: tuple[float, float] = BANDA_PPG_HZ,
) -> float:
    from src.preprocessing.filters import FilterConfig, design_highpass, design_lowpass

    cfg = FilterConfig(fs=fs, hp_cutoff_hz=0.5, hp_order=2, lp_cutoff_hz=45.0, lp_order=4)
    hp_sos = design_highpass(cfg)
    lp_sos = design_lowpass(cfg)
    ppg_sos = signal.butter(2, banda_ppg_hz, btype="bandpass", fs=fs, output="sos")

    w = np.array([float(frecuencia_hz)])
    _, gd_hp = signal.group_delay(signal.sos2tf(hp_sos), w=w, fs=fs)
    _, gd_lp = signal.group_delay(signal.sos2tf(lp_sos), w=w, fs=fs)
    gd_ecg_muestras = float(gd_hp[0] + gd_lp[0])

    _, gd_ppg = signal.group_delay(signal.sos2tf(ppg_sos), w=w, fs=fs)
    gd_ppg_muestras = float(gd_ppg[0])

    diff_muestras = gd_ppg_muestras - gd_ecg_muestras
    return float(1e3 * diff_muestras / fs)

_ESTADISTICOS: tuple[str, ...] = (
    "rms",
    "freq_media_hz",
    "freq_mediana_hz",
    "n_picos",
    "picos_lpm",
    "amp_picos_media",
    "amp_picos_sd",
    "intervalo_picos_media_ms",
    "intervalo_picos_sd_ms",
    "cruces_cero",
    "cruces_cero_por_s",
    "curtosis",
    "asimetria",
)
_PAT: tuple[str, ...] = (
    "pat_pie_media_ms",
    "pat_pie_sd_ms",
    "pat_n_latidos",
    "pat_valida",
)


def nombres_senal() -> list[str]:
    nombres = [f"feat_{s}_{e}" for s in ("ecg", "ppg") for e in _ESTADISTICOS]
    return nombres + [f"feat_{p}" for p in _PAT]


def filtrar_ppg(
    x: FloatArray,
    fs: float,
    banda_hz: tuple[float, float] = BANDA_PPG_HZ,
    mode: FilterMode = FilterMode.CAUSAL,
) -> FloatArray:
    assert_causal_for_inference(mode)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < int(fs):
        raise ValueError("Se requiere un vector 1-D de al menos 1 s de señal")
    if not np.all(np.isfinite(x)):
        raise ValueError("PPG con valores no finitos")
    sos = signal.butter(2, banda_hz, btype="bandpass", fs=fs, output="sos")
    zi = signal.sosfilt_zi(sos) * x[0]
    y, _ = signal.sosfilt(sos, x, zi=zi)
    return np.asarray(y, dtype=np.float64)


def detectar_picos_ppg(ppg_filtrado: FloatArray, fs: float) -> IntArray:
    x = np.asarray(ppg_filtrado, dtype=np.float64)
    rango = float(np.percentile(x, 95) - np.percentile(x, 5))
    if not np.isfinite(rango) or rango <= 0.0:
        return np.empty(0, dtype=np.int64)
    picos, _ = signal.find_peaks(
        x, distance=max(1, int(0.33 * fs)), prominence=0.30 * rango
    )
    return picos.astype(np.int64)


def frecuencias_media_mediana(
    x: FloatArray, fs: float, banda_hz: tuple[float, float]
) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    nperseg = int(min(x.size, 4 * fs))
    f, p = signal.welch(x - x.mean(), fs=fs, nperseg=nperseg)
    sel = (f >= banda_hz[0]) & (f <= banda_hz[1])
    f, p = f[sel], p[sel]
    total = float(p.sum())
    if f.size == 0 or total <= 0.0:
        return float("nan"), float("nan")
    media = float(np.sum(f * p) / total)
    acumulada = np.cumsum(p) / total
    mediana = float(f[int(np.searchsorted(acumulada, 0.5))])
    return media, mediana


def cruces_por_cero(x: FloatArray) -> int:
    x = np.asarray(x, dtype=np.float64)
    s = np.sign(x - x.mean())
    s = s[s != 0]
    return int(np.count_nonzero(np.diff(s)))


def estadisticos_senal(
    x: FloatArray,
    fs: float,
    picos: IntArray,
    tipo: str,
    descarte_s: float = DESCARTE_INICIAL_S,
) -> dict[str, float]:
    if tipo not in BANDA_ESPECTRAL_HZ:
        raise ValueError(f"tipo debe ser 'ecg' o 'ppg', no {tipo!r}")
    pre = f"feat_{tipo}_"
    x = np.asarray(x, dtype=np.float64)
    ini = round(descarte_s * fs)
    seg = x[ini:]
    out: dict[str, float] = {f"{pre}{e}": float("nan") for e in _ESTADISTICOS}
    if seg.size < int(2 * fs) or not np.all(np.isfinite(seg)):
        return out
    duracion_s = seg.size / fs
    centrada = seg - seg.mean()

    out[f"{pre}rms"] = float(np.sqrt(np.mean(centrada**2)))
    media, mediana = frecuencias_media_mediana(seg, fs, BANDA_ESPECTRAL_HZ[tipo])
    out[f"{pre}freq_media_hz"] = media
    out[f"{pre}freq_mediana_hz"] = mediana
    n_cruces = cruces_por_cero(seg)
    out[f"{pre}cruces_cero"] = float(n_cruces)
    out[f"{pre}cruces_cero_por_s"] = float(n_cruces / duracion_s)
    if np.std(centrada) > 0:
        out[f"{pre}curtosis"] = float(stats.kurtosis(centrada, fisher=False))
        out[f"{pre}asimetria"] = float(stats.skew(centrada))

    p = np.asarray(picos, dtype=np.int64)
    p = p[(p >= ini) & (p < x.size)]
    out[f"{pre}n_picos"] = float(p.size)
    if p.size:
        amp = x[p]
        out[f"{pre}amp_picos_media"] = float(amp.mean())
        out[f"{pre}amp_picos_sd"] = float(amp.std(ddof=1)) if p.size > 1 else 0.0
    if p.size >= 2:
        intervalos = np.diff(p) / fs
        out[f"{pre}picos_lpm"] = float(60.0 / np.median(intervalos))
        out[f"{pre}intervalo_picos_media_ms"] = float(1e3 * intervalos.mean())
        out[f"{pre}intervalo_picos_sd_ms"] = (
            float(1e3 * intervalos.std(ddof=1)) if intervalos.size > 1 else 0.0
        )
    return out


def punto_maxima_pendiente(ppg_filtrado: FloatArray, inicio: int, pico: int) -> int:
    if pico - inicio < 2:
        return pico
    d = np.diff(ppg_filtrado[inicio : pico + 1])
    return int(inicio + np.argmax(d))


def pies_ppg(
    ppg_filtrado: FloatArray,
    picos: IntArray,
    fs: float,
    busqueda_s: float = BUSQUEDA_PIE_S,
) -> IntArray:
    x = np.asarray(ppg_filtrado, dtype=np.float64)
    q = np.sort(np.asarray(picos, dtype=np.int64))
    n_busqueda = max(2, round(busqueda_s * fs))
    pies: list[int] = []
    previo = -1
    for pico in q:
        inicio = max(0, int(pico) - n_busqueda, previo + 1)
        pies.append(punto_maxima_pendiente(x, inicio, int(pico)))
        previo = int(pico)
    return np.unique(np.asarray(pies, dtype=np.int64))


def emparejar_r_pie(
    r_picos: IntArray,
    pies: IntArray,
    fs: float,
    ventana_s: tuple[float, float] = VENTANA_PAT_S,
) -> list[tuple[int, int]]:
    r = np.sort(np.asarray(r_picos, dtype=np.int64))
    p = np.sort(np.asarray(pies, dtype=np.int64))
    if r.size < 2 or p.size < 2:
        return []
    lo_ms, hi_ms = 1e3 * ventana_s[0], 1e3 * ventana_s[1]
    lags = (p[None, :] - r[:, None]) / fs * 1e3
    candidatos = lags[(lags >= lo_ms) & (lags <= hi_ms)]
    if candidatos.size == 0:
        return []
    bordes = np.arange(lo_ms, hi_ms + BIN_MODA_PAT_MS, BIN_MODA_PAT_MS)
    h, _ = np.histogram(candidatos, bins=bordes)
    h = np.convolve(h, np.ones(3), mode="same")
    moda = float(bordes[int(np.argmax(h))] + BIN_MODA_PAT_MS / 2.0)

    pares: list[tuple[int, int]] = []
    usados: set[int] = set()
    for i in range(r.size):
        dif = np.abs(lags[i] - moda)
        j = int(np.argmin(dif))
        if dif[j] <= TOLERANCIA_PAT_MS and j not in usados:
            usados.add(j)
            pares.append((int(r[i]), int(p[j])))
    return pares


def tiempo_llegada_pulso(
    r_picos: IntArray,
    ppg_picos: IntArray,
    ppg_filtrado: FloatArray,
    fs: float,
    ventana_s: tuple[float, float] = VENTANA_PAT_S,
    descarte_s: float = DESCARTE_INICIAL_S,
    compensar_retardo_filtro: bool = COMPENSAR_RETARDO_FILTRO,
    min_latidos: int = PAT_MIN_LATIDOS,
    sd_max_ms: float = PAT_SD_MAX_MS,
) -> dict[str, float]:
    out: dict[str, float] = {f"feat_{p}": float("nan") for p in _PAT}
    out["feat_pat_n_latidos"] = 0.0
    out["feat_pat_valida"] = 0.0
    r = np.asarray(r_picos, dtype=np.int64)
    r = r[r >= round(descarte_s * fs)]
    q = np.asarray(ppg_picos, dtype=np.int64)
    if r.size == 0 or q.size == 0:
        return out
    pies = pies_ppg(ppg_filtrado, q, fs)
    dt_filtro_ms = retardo_grupo_filtros_ms(fs) if compensar_retardo_filtro else 0.0
    pat = [
        1e3 * (pie - ri) / fs - dt_filtro_ms
        for ri, pie in emparejar_r_pie(r, pies, fs, ventana_s)
    ]
    pat = [v for v in pat if v > 0]
    out["feat_pat_n_latidos"] = float(len(pat))
    if len(pat) < max(2, min_latidos):
        return out
    a = np.asarray(pat, dtype=np.float64)
    sd = float(a.std(ddof=1))
    if sd > sd_max_ms:
        return out
    out["feat_pat_pie_media_ms"] = float(a.mean())
    out["feat_pat_pie_sd_ms"] = sd
    out["feat_pat_valida"] = 1.0
    return out


def extraer_ecg_ppg(
    ecg_filtrado: FloatArray,
    ppg_crudo: FloatArray | None,
    fs: float,
    r_picos: IntArray,
) -> tuple[dict[str, float], IntArray]:
    feats = {n: float("nan") for n in nombres_senal()}
    feats["feat_pat_n_latidos"] = 0.0
    feats["feat_pat_valida"] = 0.0
    feats.update(estadisticos_senal(ecg_filtrado, fs, r_picos, "ecg"))
    picos_ppg = np.empty(0, dtype=np.int64)
    if ppg_crudo is None:
        return feats, picos_ppg
    ppg = np.asarray(ppg_crudo, dtype=np.float64).ravel()
    if ppg.size < int(2 * fs) or not np.all(np.isfinite(ppg)) or np.ptp(ppg) == 0:
        return feats, picos_ppg
    ppg_f = filtrar_ppg(ppg, fs)
    picos_ppg = detectar_picos_ppg(ppg_f, fs)
    feats.update(estadisticos_senal(ppg_f, fs, picos_ppg, "ppg"))
    feats.update(tiempo_llegada_pulso(r_picos, picos_ppg, ppg_f, fs))
    return feats, picos_ppg
