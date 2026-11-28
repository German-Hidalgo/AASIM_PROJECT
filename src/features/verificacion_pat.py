from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.features.signal_features import (
    COMPENSAR_RETARDO_FILTRO,
    RANGO_PAT_FISIOLOGICO_MS,
    VENTANA_PAT_PICO_LEGADO_S as VENTANA_PAT_S,
    detectar_picos_ppg,
    filtrar_ppg,
    punto_maxima_pendiente,
    retardo_grupo_filtros_ms,
)
from src.preprocessing.filters import FilterConfig, apply_filter_chain
from src.sqi.quality_assessment import match_beats, pan_tompkins_detector

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ResumenAuditoriaPAT:
    n_ventanas: int
    n_latidos_total: int
    n_latidos_fisiologicos: int
    fraccion_fisiologica: float
    pat_pico_media_ms: float
    pat_pico_mediana_ms: float
    pat_pico_sd_ms: float
    pat_pend_media_ms: float
    retardo_compensado_ms: float
    concordancia_picos_f1: float
    cumple_criterio: bool

    def a_dict(self) -> dict[str, Any]:
        return {
            "n_ventanas": self.n_ventanas,
            "n_latidos_total": self.n_latidos_total,
            "n_latidos_fisiologicos": self.n_latidos_fisiologicos,
            "fraccion_fisiologica": float(self.fraccion_fisiologica),
            "pat_pico_media_ms": float(self.pat_pico_media_ms),
            "pat_pico_mediana_ms": float(self.pat_pico_mediana_ms),
            "pat_pico_sd_ms": float(self.pat_pico_sd_ms),
            "pat_pend_media_ms": float(self.pat_pend_media_ms),
            "retardo_compensado_ms": float(self.retardo_compensado_ms),
            "concordancia_picos_f1": float(self.concordancia_picos_f1),
            "cumple_criterio": bool(self.cumple_criterio),
        }


def auditar_pat_ventana(
    ecg_crudo: FloatArray,
    ppg_crudo: FloatArray,
    fs: float = 125.0,
    ppg_picos_ref: IntArray | None = None,
    rango_fisiologico_ms: tuple[float, float] = RANGO_PAT_FISIOLOGICO_MS,
    compensar_filtro: bool = COMPENSAR_RETARDO_FILTRO,
) -> dict[str, Any]:
    ecg = np.asarray(ecg_crudo, dtype=np.float64).ravel()
    ppg = np.asarray(ppg_crudo, dtype=np.float64).ravel()
    filt_ecg = apply_filter_chain(ecg, FilterConfig(fs)).signal
    r_picos = pan_tompkins_detector(filt_ecg, fs)

    if ppg.size != ecg.size or not np.all(np.isfinite(ppg)) or np.ptp(ppg) == 0:
        return {
            "n_latidos": 0,
            "pat_picos_ms": [],
            "pat_pend_ms": [],
            "fraccion_fisiologica": 0.0,
            "f1_picos": float("nan"),
        }

    ppg_f = filtrar_ppg(ppg, fs)
    picos_ppg = detectar_picos_ppg(ppg_f, fs)

    dt_ms = retardo_grupo_filtros_ms(fs) if compensar_filtro else 0.0
    lo, hi = int(VENTANA_PAT_S[0] * fs), int(VENTANA_PAT_S[1] * fs)
    q = np.sort(picos_ppg)

    pat_picos: list[float] = []
    pat_pends: list[float] = []
    for ri in r_picos:
        if ri < round(1.0 * fs):
            continue
        k = int(np.searchsorted(q, ri + lo))
        if k >= q.size or q[k] > ri + hi:
            continue
        pico = int(q[k])
        pend = punto_maxima_pendiente(ppg_f, int(ri), pico)
        v_pico = 1e3 * (pico - ri) / fs - dt_ms
        v_pend = 1e3 * (pend - ri) / fs - dt_ms
        if v_pico <= 0 or v_pend <= 0:
            continue
        pat_picos.append(v_pico)
        pat_pends.append(v_pend)

    n = len(pat_picos)
    fisiologicos = sum(
        1 for p in pat_picos if rango_fisiologico_ms[0] <= p <= rango_fisiologico_ms[1]
    )
    frac = (fisiologicos / n) if n > 0 else 0.0

    f1 = float("nan")
    if ppg_picos_ref is not None and len(ppg_picos_ref) > 0:
        tol = max(1, int(0.05 * fs))
        tp = match_beats(np.sort(np.asarray(picos_ppg)), np.sort(np.asarray(ppg_picos_ref)), tol)
        fp = len(picos_ppg) - tp
        fn = len(ppg_picos_ref) - tp
        den = 2 * tp + fp + fn
        f1 = float(2 * tp / den) if den > 0 else 0.0

    return {
        "n_latidos": n,
        "pat_picos_ms": pat_picos,
        "pat_pend_ms": pat_pends,
        "fraccion_fisiologica": frac,
        "f1_picos": f1,
        "r_picos": r_picos,
        "ppg_picos": picos_ppg,
    }


def auditar_coleccion_ventanas(
    ecgs: list[FloatArray],
    ppgs: list[FloatArray],
    fs: float = 125.0,
    ppg_refs: list[IntArray] | None = None,
    rango_fisiologico_ms: tuple[float, float] = RANGO_PAT_FISIOLOGICO_MS,
    compensar_filtro: bool = COMPENSAR_RETARDO_FILTRO,
) -> ResumenAuditoriaPAT:
    todos_pat_pico: list[float] = []
    todos_pat_pend: list[float] = []
    f1_list: list[float] = []

    for i, (ecg, ppg) in enumerate(zip(ecgs, ppgs)):
        ref = ppg_refs[i] if ppg_refs is not None else None
        res = auditar_pat_ventana(
            ecg,
            ppg,
            fs=fs,
            ppg_picos_ref=ref,
            rango_fisiologico_ms=rango_fisiologico_ms,
            compensar_filtro=compensar_filtro,
        )
        todos_pat_pico.extend(res["pat_picos_ms"])
        todos_pat_pend.extend(res["pat_pend_ms"])
        if ppg_refs is not None:
            f1_list.append(res["f1_picos"])

    n_tot = len(todos_pat_pico)
    if n_tot == 0:
        return ResumenAuditoriaPAT(
            n_ventanas=len(ecgs),
            n_latidos_total=0,
            n_latidos_fisiologicos=0,
            fraccion_fisiologica=0.0,
            pat_pico_media_ms=float("nan"),
            pat_pico_mediana_ms=float("nan"),
            pat_pico_sd_ms=float("nan"),
            pat_pend_media_ms=float("nan"),
            retardo_compensado_ms=retardo_grupo_filtros_ms(fs) if compensar_filtro else 0.0,
            concordancia_picos_f1=0.0,
            cumple_criterio=False,
        )

    arr_pico = np.asarray(todos_pat_pico)
    arr_pend = np.asarray(todos_pat_pend)
    n_fis = int(
        np.sum(
            (arr_pico >= rango_fisiologico_ms[0]) & (arr_pico <= rango_fisiologico_ms[1])
        )
    )
    frac_fis = float(n_fis / n_tot)
    f1_validos = [x for x in f1_list if not np.isnan(x)]
    f1_media = float(np.mean(f1_validos)) if f1_validos else float("nan")

    dt_comp = retardo_grupo_filtros_ms(fs) if compensar_filtro else 0.0
    cumple = (frac_fis >= 0.90) and (np.isnan(f1_media) or f1_media >= 0.90)

    return ResumenAuditoriaPAT(
        n_ventanas=len(ecgs),
        n_latidos_total=n_tot,
        n_latidos_fisiologicos=n_fis,
        fraccion_fisiologica=frac_fis,
        pat_pico_media_ms=float(np.mean(arr_pico)),
        pat_pico_mediana_ms=float(np.median(arr_pico)),
        pat_pico_sd_ms=float(np.std(arr_pico, ddof=1)) if n_tot > 1 else 0.0,
        pat_pend_media_ms=float(np.mean(arr_pend)),
        retardo_compensado_ms=dt_comp,
        concordancia_picos_f1=f1_media,
        cumple_criterio=cumple,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Paso 3 - auditoría del PAT sobre la muestra real")
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--particiones", nargs="+", default=["train", "val"])
    p.add_argument(
        "--min-fraccion",
        type=float,
        default=0.90,
        help="fracción mínima de PAT en 150-400 ms (propuesta: ajústela al plan)",
    )
    p.add_argument(
        "--max-por-paciente",
        type=int,
        default=20,
        help="máximo de ventanas por paciente (evita sesgar hacia los primeros)",
    )
    p.add_argument("--out", type=Path, default=None, help="JSON con el resumen")
    args = p.parse_args(argv)

    ecgs: list[FloatArray] = []
    ppgs: list[FloatArray] = []
    for part in args.particiones:
        for ruta in sorted(args.splits.glob(f"{part}/*/senales.npz")):
            with np.load(ruta, allow_pickle=False) as z:
                ecg, ppg, flags = z["ecg"], z["ppg"], z["quality_flag"]
            n_paciente = 0
            for j in range(ecg.shape[0]):
                if int(flags[j]) != 0 or not np.all(np.isfinite(ppg[j])):
                    continue
                ecgs.append(np.asarray(ecg[j], dtype=np.float64))
                ppgs.append(np.asarray(ppg[j], dtype=np.float64))
                n_paciente += 1
                if n_paciente >= args.max_por_paciente:
                    break
    if not ecgs:
        print(f"ERROR: no hay ventanas aceptadas con PPG en {args.splits}.", flush=True)
        return 2

    resumen = auditar_coleccion_ventanas(ecgs, ppgs, fs=125.0)
    datos = resumen.a_dict()
    datos["min_fraccion_exigida"] = args.min_fraccion
    print(json.dumps(datos, indent=2, ensure_ascii=False, default=float))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(datos, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
        )
    if resumen.n_latidos_total == 0 or resumen.fraccion_fisiologica < args.min_fraccion:
        print(
            f"ERROR PAT: solo {resumen.fraccion_fisiologica:.1%} de los PAT cae en "
            f"{RANGO_PAT_FISIOLOGICO_MS[0]:.0f}-{RANGO_PAT_FISIOLOGICO_MS[1]:.0f} ms "
            f"(mínimo {args.min_fraccion:.0%}).",
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
