from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.features.signal_features import (
    DESCARTE_INICIAL_S,
    VENTANA_PAT_S,
    detectar_picos_ppg,
    emparejar_r_pie,
    filtrar_ppg,
    pies_ppg,
    tiempo_llegada_pulso,
)
from src.preprocessing.filters import FilterConfig, apply_filter_chain
from src.sqi.quality_assessment import pan_tompkins_detector

DIR_SENALES = Path("data/processed/pulsedb_muestra/senales")


@dataclass(frozen=True)
class PatVentana:
    caracteristicas: dict[str, float]
    retardos_ms: np.ndarray


def _vacia() -> PatVentana:
    return PatVentana(
        caracteristicas={
            "feat_pat_pie_media_ms": float("nan"),
            "feat_pat_pie_sd_ms": float("nan"),
            "feat_pat_n_latidos": 0.0,
            "feat_pat_valida": 0.0,
        },
        retardos_ms=np.empty(0),
    )


def pat_de_ventana(ecg_crudo: np.ndarray, ppg_crudo: np.ndarray, fs: float) -> PatVentana:
    ecg = np.asarray(ecg_crudo, dtype=np.float64).ravel()
    ppg = np.asarray(ppg_crudo, dtype=np.float64).ravel()
    if (
        ecg.size < int(2 * fs)
        or ppg.size != ecg.size
        or not np.all(np.isfinite(ecg))
        or not np.all(np.isfinite(ppg))
        or np.ptp(ppg) == 0
    ):
        return _vacia()
    ecg_f = apply_filter_chain(ecg, FilterConfig(fs)).signal
    r = np.asarray(pan_tompkins_detector(ecg_f, fs), dtype=np.int64)
    ppg_f = filtrar_ppg(ppg, fs)
    picos = detectar_picos_ppg(ppg_f, fs)
    feats = tiempo_llegada_pulso(r, picos, ppg_f, fs)
    r_eval = r[r >= round(DESCARTE_INICIAL_S * fs)]
    pares = emparejar_r_pie(r_eval, pies_ppg(ppg_f, picos, fs), fs, VENTANA_PAT_S)
    retardos = np.asarray([1e3 * (p - ri) / fs for ri, p in pares], dtype=float)
    return PatVentana(caracteristicas=feats, retardos_ms=retardos[retardos > 0])


def iterar_paciente(
    ruta_npz: Path, solo_aceptadas: bool = True
) -> Iterator[tuple[int, float, PatVentana]]:
    with np.load(ruta_npz, allow_pickle=False) as z:
        ecg, ppg = z["ecg"], z["ppg"]
        win = z["win_index"].astype(np.int64)
        sbp = z["sbp_mmhg"].astype(float)
        flags = z["quality_flag"].astype(np.int64)
        fs = float(z["fs"]) if "fs" in z.files else 125.0
    for j in range(ecg.shape[0]):
        if solo_aceptadas and int(flags[j]) != 0:
            continue
        yield int(win[j]), float(sbp[j]), pat_de_ventana(ecg[j], ppg[j], fs)


def ruta_npz(subject_id: str, dir_senales: Path = DIR_SENALES) -> Path | None:
    candidata = Path(dir_senales) / f"{subject_id}.npz"
    if candidata.exists():
        return candidata
    for particion in ("train", "val", "test"):
        alt = Path("data/splits") / particion / subject_id / "senales.npz"
        if alt.exists():
            return alt
    return None
