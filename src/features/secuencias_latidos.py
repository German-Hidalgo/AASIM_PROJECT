from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.features.signal_features import (
    COMPENSAR_RETARDO_FILTRO,
    VENTANA_PAT_PICO_LEGADO_S as VENTANA_PAT_S,
    detectar_picos_ppg,
    filtrar_ppg,
    punto_maxima_pendiente,
    retardo_grupo_filtros_ms,
)
from src.preprocessing.filters import FilterConfig, apply_filter_chain
from src.sqi.quality_assessment import pan_tompkins_detector

FloatArray = NDArray[np.float64]

FS_PULSEDB: float = 125.0
N_MUESTRAS: int = 1250

MAX_LATIDOS: int = 30

CARACTERISTICAS_LATIDO: tuple[str, ...] = (
    "rr_ms",
    "pat_pico_ms",
    "pat_pendiente_ms",
    "tiempo_subida_ms",
    "amp_rel_ppg",
)


def latidos_de_ventana(
    ecg_crudo: FloatArray,
    ppg_crudo: FloatArray | None,
    fs: float = FS_PULSEDB,
) -> FloatArray:
    ecg = np.asarray(ecg_crudo, dtype=np.float64).ravel()
    filtrado = apply_filter_chain(ecg, FilterConfig(fs)).signal
    r = np.asarray(pan_tompkins_detector(filtrado, fs), dtype=np.int64)
    if r.size < 2:
        return np.empty((0, len(CARACTERISTICAS_LATIDO)), dtype=np.float64)

    ppg_f: FloatArray | None = None
    picos_ppg = np.empty(0, dtype=np.int64)
    rango_ppg = np.nan
    if ppg_crudo is not None:
        ppg = np.asarray(ppg_crudo, dtype=np.float64).ravel()
        if ppg.size == ecg.size and np.all(np.isfinite(ppg)) and np.ptp(ppg) > 0:
            ppg_f = filtrar_ppg(ppg, fs)
            picos_ppg = detectar_picos_ppg(ppg_f, fs)
            rango_ppg = float(np.percentile(ppg_f, 95) - np.percentile(ppg_f, 5))

    rr_ms = np.diff(r) / fs * 1e3
    rr_ms = np.append(rr_ms, rr_ms[-1])
    lo, hi = int(VENTANA_PAT_S[0] * fs), int(VENTANA_PAT_S[1] * fs)
    dt_filtro_ms = retardo_grupo_filtros_ms(fs) if COMPENSAR_RETARDO_FILTRO else 0.0
    q = np.sort(picos_ppg)

    filas = np.full((r.size, len(CARACTERISTICAS_LATIDO)), np.nan, dtype=np.float64)
    filas[:, 0] = rr_ms
    for i, ri in enumerate(r):
        k = int(np.searchsorted(q, ri + lo))
        if ppg_f is None or k >= q.size or q[k] > ri + hi:
            continue
        pico = int(q[k])
        pend = punto_maxima_pendiente(ppg_f, int(ri), pico)
        v1 = (pico - ri) / fs * 1e3 - dt_filtro_ms
        v2 = (pend - ri) / fs * 1e3 - dt_filtro_ms
        filas[i, 1] = v1 if v1 > 0 else np.nan
        filas[i, 2] = v2 if v2 > 0 else np.nan
        filas[i, 3] = (pico - pend) / fs * 1e3
        if np.isfinite(rango_ppg) and rango_ppg > 0:
            filas[i, 4] = float((ppg_f[pico] - ppg_f[pend]) / rango_ppg)
    return filas


secuencias_de_latidos = latidos_de_ventana


def senal_filtrada(
    ecg_crudo: FloatArray, ppg_crudo: FloatArray | None, fs: float = FS_PULSEDB
) -> FloatArray:
    ecg = np.asarray(ecg_crudo, dtype=np.float64).ravel()
    canal_ecg = apply_filter_chain(ecg, FilterConfig(fs)).signal
    canal_ppg = np.zeros_like(canal_ecg)
    if ppg_crudo is not None:
        ppg = np.asarray(ppg_crudo, dtype=np.float64).ravel()
        if ppg.size == ecg.size and np.all(np.isfinite(ppg)) and np.ptp(ppg) > 0:
            canal_ppg = filtrar_ppg(ppg, fs)
    return np.stack([canal_ecg, canal_ppg]).astype(np.float32)


def _rellenar(sec: FloatArray, max_latidos: int) -> tuple[FloatArray, FloatArray]:
    t = min(sec.shape[0], max_latidos)
    x = np.zeros((max_latidos, len(CARACTERISTICAS_LATIDO)), dtype=np.float32)
    m = np.zeros(max_latidos, dtype=np.float32)
    x[:t] = sec[:t]
    m[:t] = 1.0
    return x, m


def construir_dataset(
    splits_dir: Path,
    out_dir: Path,
    max_latidos: int = MAX_LATIDOS,
    solo_aceptadas: bool = True,
) -> dict[str, Any]:
    from src.partitioning.organizar_splits import PARTICIONES, verificar_splits

    splits_dir, out_dir = Path(splits_dir), Path(out_dir)
    verificar_splits(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resumen: dict[str, Any] = {
        "max_latidos": max_latidos,
        "caracteristicas": list(CARACTERISTICAS_LATIDO),
        "particiones": {},
    }
    algun_npz = False
    for particion in PARTICIONES:
        xs, ms, sigs, ys, yd, sujetos, winidx = [], [], [], [], [], [], []
        for npz_ruta in sorted(splits_dir.glob(f"{particion}/*/senales.npz")):
            algun_npz = True
            sujeto = npz_ruta.parent.name
            with np.load(npz_ruta) as z:
                ecg, ppg = z["ecg"], z["ppg"]
                flags = z["quality_flag"]
                sbp, dbp, wi = z["sbp_mmhg"], z["dbp_mmhg"], z["win_index"]
            for j in range(ecg.shape[0]):
                if solo_aceptadas and int(flags[j]) != 0:
                    continue
                ppg_j = ppg[j] if np.any(np.isfinite(ppg[j])) else None
                sec = latidos_de_ventana(ecg[j], ppg_j)
                if sec.shape[0] < 2:
                    continue
                x, m = _rellenar(sec, max_latidos)
                xs.append(x)
                ms.append(m)
                sigs.append(senal_filtrada(ecg[j], ppg_j))
                ys.append(float(sbp[j]))
                yd.append(float(dbp[j]))
                sujetos.append(sujeto)
                winidx.append(int(wi[j]))
        if not xs:
            resumen["particiones"][particion] = {"n_ventanas": 0, "n_pacientes": 0}
            continue
        x_lat = np.stack(xs)
        mask = np.stack(ms)
        np.savez_compressed(
            out_dir / f"{particion}.npz",
            x_latidos=x_lat,
            mascara=mask,
            x_senal=np.stack(sigs),
            y_sbp=np.asarray(ys, dtype=np.float64),
            y_dbp=np.asarray(yd, dtype=np.float64),
            sujeto=np.asarray(sujetos),
            win_index=np.asarray(winidx, dtype=np.int64),
        )
        con_pat = np.isfinite(np.where(mask > 0, x_lat[:, :, 1], np.nan))
        resumen["particiones"][particion] = {
            "n_ventanas": int(x_lat.shape[0]),
            "n_pacientes": len(set(sujetos)),
            "latidos_por_ventana_mediana": float(np.median(mask.sum(axis=1))),
            "pct_latidos_con_pat": round(float(con_pat.sum() / mask.sum()) * 100, 1),
        }
    if not algun_npz:
        raise FileNotFoundError(
            f"Ningún paciente en {splits_dir} tiene senales.npz. La muestra actual se "
            "generó con la versión anterior del muestreador (sin señales crudas): "
            "ejecute antes la subfase B3 (--fase 2 --pasos muestra,particiones,"
            "carpetas --forzar) en la máquina con PulseDB."
        )
    (out_dir / "resumen_secuencias.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return resumen


def cargar_particion(out_dir: Path, particion: str) -> dict[str, np.ndarray]:
    ruta = Path(out_dir) / f"{particion}.npz"
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}; ejecute antes el paso 'secuencias' de la Fase 3."
        )
    with np.load(ruta, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--out", type=Path, default=Path("data/processed/secuencias"))
    p.add_argument("--max-latidos", type=int, default=MAX_LATIDOS)
    args = p.parse_args(argv)
    resumen = construir_dataset(args.splits, args.out, args.max_latidos)
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
