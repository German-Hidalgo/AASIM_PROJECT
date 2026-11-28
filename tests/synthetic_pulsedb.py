from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import synthetic_ecg as se

FS: float = 125.0
N_MUESTRAS: int = 1250


def pas_desde_pat(pat_ms: float) -> float:
    return 230.0 - 0.4 * pat_ms


def ventana_sintetica(
    rng: np.random.Generator,
    pat_ms: float,
    hr_bpm: float,
    seed: int,
    retardo_equipo_ms: float = 0.0,
) -> dict[str, np.ndarray]:
    rec = se.make_ecg(10.0, FS, hr_bpm, seed=seed)
    ecg = se.contaminate(rec.ecg_mv, FS, seed=seed + 1, mains_hz=60.0, mains_amp=0.05)
    t = np.arange(N_MUESTRAS) / FS
    ppg = np.zeros(N_MUESTRAS)
    picos_ppg = []
    for r in rec.r_peaks:
        c = r / FS + (pat_ms + retardo_equipo_ms) / 1e3
        ppg += np.exp(-0.5 * ((t - c) / 0.07) ** 2)
        ppg += 0.35 * np.exp(-0.5 * ((t - c - 0.28) / 0.06) ** 2)
        if c * FS < N_MUESTRAS:
            picos_ppg.append(round(c * FS))
    ppg = 2.0 + ppg + rng.normal(0.0, 0.01, N_MUESTRAS)
    return {
        "ecg": ecg,
        "ppg": ppg,
        "r": rec.r_peaks.astype(float),
        "ppg_picos": np.asarray(picos_ppg, dtype=float),
    }


def escribir_sujeto(
    ruta: Path,
    n_ventanas: int,
    seed: int,
    pat_base_ms: float | None = None,
    retardo_equipo_ms: float = 0.0,
) -> None:
    rng = np.random.default_rng(seed)
    pat_base = pat_base_ms if pat_base_ms is not None else rng.uniform(190, 310)
    hr = rng.uniform(60, 95)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(ruta, "w") as h:
        refs = h.create_group("#refs#")
        g = h.create_group("Subj_Wins")
        campos: dict[str, list[h5py.Reference]] = {}
        contador = [0]

        def guardar(campo: str, valor: np.ndarray) -> None:
            nombre = f"r{contador[0]}"
            contador[0] += 1
            ds = refs.create_dataset(nombre, data=np.atleast_2d(valor))
            campos.setdefault(campo, []).append(ds.ref)

        for j in range(n_ventanas):
            pat = float(np.clip(pat_base + rng.normal(0, 12), 160, 340))
            v = ventana_sintetica(
                rng, pat, hr, seed=seed * 1000 + j, retardo_equipo_ms=retardo_equipo_ms
            )
            sbp = pas_desde_pat(pat) + rng.normal(0, 3)
            guardar("ECG_Raw", v["ecg"])
            guardar("PPG_Raw", v["ppg"])
            guardar("ECG_RPeaks", v["r"])
            guardar("PPG_SPeaks", v["ppg_picos"])
            guardar("SegSBP", np.array([sbp]))
            guardar("SegDBP", np.array([0.6 * sbp + rng.normal(0, 2)]))
            guardar("ABP_Lag", np.array([float(rng.integers(-5, 5))]))
            guardar("IncludeFlag", np.array([1.0]))
            guardar("PPG_ABP_Corr", np.array([0.95]))
        dt = h5py.special_dtype(ref=h5py.Reference)
        for campo, lista in campos.items():
            ds = g.create_dataset(campo, (1, len(lista)), dtype=dt)
            for j, r in enumerate(lista):
                ds[0, j] = r
