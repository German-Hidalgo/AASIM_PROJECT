from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from src.features.extract_features import feature_names, process_window
from src.features.signal_features import extraer_ecg_ppg, nombres_senal
from src.preprocessing.filters import (
    FilterConfig,
    apply_filter_chain,
    censor_reference_labels,
)
from src.sqi.quality_assessment import (
    flatline_fraction,
    match_beats,
    pan_tompkins_detector,
)

FS_PULSEDB: float = 125.0
CARPETA_FUENTE: dict[str, str] = {"MIMIC": "PulseDB_MIMIC", "VitalDB": "PulseDB_Vital"}
COLUMNAS_BASE: tuple[str, ...] = (
    "subject_id",
    "source",
    "biological_sex",
    "age",
    "win_index",
    "sbp_mmhg",
    "dbp_mmhg",
    "label_reason_code",
    "abp_lag_samples",
    "include_flag",
    "ppg_abp_corr",
    "raw_std_mv",
    "raw_ptp_mv",
    "flatline_fraction",
    "mains_detected",
    "mains_hz",
    "bsqi",
    "ksqi",
    "psqi",
    "ssqi",
    "sqi_composite",
    "quality_flag",
    "failed_criteria",
    "n_beats",
    "hr_bpm",
    "rpeak_f1_vs_pulsedb",
    "ppg_disponible",
    "ppg_f1_vs_pulsedb",
    "latency_ms",
)


def columnas_salida() -> list[str]:
    return [*COLUMNAS_BASE, *feature_names(), *nombres_senal()]


def _leer(h: h5py.File, grupo: h5py.Group, campo: str, j: int) -> np.ndarray:
    ref = grupo[campo][0, j]
    if not isinstance(ref, h5py.Reference):
        return np.array([np.nan])
    return np.asarray(h[ref])


def _leer_opcional(h: h5py.File, grupo: h5py.Group, campo: str, j: int) -> np.ndarray:
    if campo not in grupo:
        return np.array([np.nan])
    return _leer(h, grupo, campo, j)


def _f1_picos(a: np.ndarray, b: np.ndarray, tol: int) -> float:
    if a.size == 0 and b.size == 0:
        return 1.0
    if a.size == 0 or b.size == 0:
        return 0.0
    tp = match_beats(a, b, tol)
    return float(2.0 * tp / (a.size + b.size))


def seleccionar_sujetos(
    sujetos: pd.DataFrame,
    correspondencia: pd.DataFrame,
    n_por_fuente: int,
    semilla: int,
) -> pd.DataFrame:
    df = sujetos.merge(correspondencia, on="subject_id")
    df = df[df["Subj_Age"] >= 18.0]
    elegidos = []
    for fuente in CARPETA_FUENTE:
        sub = df[df["source"] == fuente].sort_values("subject_id")
        elegidos.append(sub.sample(n=min(n_por_fuente, len(sub)), random_state=semilla))
    plan = pd.concat(elegidos, ignore_index=True)
    plan["_orden"] = plan.groupby("source").cumcount()
    plan = plan.sort_values(["_orden", "source"], kind="stable")
    return plan.drop(columns="_orden").reset_index(drop=True)


def procesar_sujeto(
    ruta: Path,
    fila: pd.Series,
    k_ventanas: int,
    rng: np.random.Generator,
    escritor: Any,
    columnas_feat: list[str],
    dir_ventanas: Path,
    dir_senales: Path | None = None,
    factor_intentos: int = 3,
) -> int:
    cfg = FilterConfig(FS_PULSEDB)
    n_muestras = int(10 * FS_PULSEDB)
    n_escritas = 0
    n_utiles = 0
    guardar: dict[str, list[np.ndarray]] = {"aceptadas": [], "rechazadas": []}
    senales: dict[str, list[Any]] = {
        k: [] for k in ("ecg", "ppg", "win_index", "sbp", "dbp", "quality_flag")
    }
    with h5py.File(ruta, "r") as h:
        g = h["Subj_Wins"]
        n = g["SegSBP"].shape[1]
        tamano = min(max(1, factor_intentos) * k_ventanas, n)
        idx = np.sort(rng.choice(n, size=tamano, replace=False))
        for j in idx:
            if n_utiles >= k_ventanas:
                break
            ecg = _leer(h, g, "ECG_Raw", j).ravel().astype(np.float64)
            sbp = float(_leer(h, g, "SegSBP", j).ravel()[0])
            dbp = float(_leer(h, g, "SegDBP", j).ravel()[0])
            lag = float(_leer(h, g, "ABP_Lag", j).ravel()[0])
            inc_raw = float(_leer(h, g, "IncludeFlag", j).ravel()[0])
            inc = int(inc_raw) if np.isfinite(inc_raw) else -1
            corr = float(_leer(h, g, "PPG_ABP_Corr", j).ravel()[0])
            picos_ref = _leer(h, g, "ECG_RPeaks", j).ravel().astype(np.float64)
            picos_ref = picos_ref[np.isfinite(picos_ref)].astype(int)
            ppg = _leer_opcional(h, g, "PPG_Raw", j).ravel().astype(np.float64)
            ppg_ok = bool(ppg.size == n_muestras and np.all(np.isfinite(ppg)))
            picos_ppg_ref = _leer_opcional(h, g, "PPG_SPeaks", j).ravel()
            picos_ppg_ref = picos_ppg_ref[np.isfinite(picos_ppg_ref)].astype(int)
            cens = censor_reference_labels(np.array([sbp]), np.array([dbp]))
            fila_out: dict[str, Any] = {
                "subject_id": fila["subject_id"],
                "source": fila["source"],
                "biological_sex": fila["biological_sex"],
                "age": fila["Subj_Age"],
                "win_index": int(j),
                "sbp_mmhg": sbp,
                "dbp_mmhg": dbp,
                "label_reason_code": int(cens.reason_code[0]),
                "abp_lag_samples": lag,
                "include_flag": inc,
                "ppg_abp_corr": corr,
                "ppg_disponible": int(ppg_ok),
            }
            if not np.all(np.isfinite(ecg)) or ecg.size != n_muestras:
                fila_out.update({"quality_flag": 1, "failed_criteria": "no_finito"})
            else:
                filt = apply_filter_chain(ecg, cfg)
                res = process_window(ecg, FS_PULSEDB, cfg)
                q = res.quality
                pt = pan_tompkins_detector(filt.signal, FS_PULSEDB)
                rr = np.diff(pt) / FS_PULSEDB
                fila_out.update(
                    {
                        "raw_std_mv": float(np.std(ecg)),
                        "raw_ptp_mv": float(np.ptp(ecg)),
                        "flatline_fraction": flatline_fraction(ecg, FS_PULSEDB),
                        "mains_detected": int(filt.mains.detected),
                        "mains_hz": filt.mains.frequency_hz,
                        "bsqi": q.bsqi,
                        "ksqi": q.ksqi,
                        "psqi": q.psqi,
                        "ssqi": q.ssqi,
                        "sqi_composite": q.sqi_composite,
                        "quality_flag": q.quality_flag,
                        "failed_criteria": "|".join(q.failed_criteria),
                        "n_beats": int(pt.size),
                        "hr_bpm": float(60.0 / np.median(rr)) if rr.size else np.nan,
                        "rpeak_f1_vs_pulsedb": _f1_picos(
                            pt, picos_ref, int(0.05 * FS_PULSEDB)
                        ),
                        "latency_ms": 1e3 * res.total_latency_s,
                    }
                )
                if res.features is not None:
                    fila_out.update(res.features.features)
                basicas, picos_ppg = extraer_ecg_ppg(
                    filt.signal, ppg if ppg_ok else None, FS_PULSEDB, pt
                )
                fila_out.update(basicas)
                if ppg_ok:
                    fila_out["ppg_f1_vs_pulsedb"] = _f1_picos(
                        picos_ppg, picos_ppg_ref, int(0.05 * FS_PULSEDB)
                    )
                clave = "aceptadas" if q.quality_flag == 0 else "rechazadas"
                if len(guardar[clave]) < 4:
                    guardar[clave].append(ecg)
            if ecg.size == n_muestras:
                senales["ecg"].append(ecg.astype(np.float32))
                senales["ppg"].append(
                    ppg.astype(np.float32)
                    if ppg.size == n_muestras
                    else np.full(n_muestras, np.nan, dtype=np.float32)
                )
                senales["win_index"].append(int(j))
                senales["sbp"].append(sbp)
                senales["dbp"].append(dbp)
                senales["quality_flag"].append(int(fila_out.get("quality_flag", 1)))
            escritor.writerow(
                [fila_out.get(c, "") for c in (*COLUMNAS_BASE, *columnas_feat)]
            )
            n_escritas += 1
            if (
                fila_out.get("quality_flag", 1) == 0
                and fila_out["label_reason_code"] == 0
            ):
                n_utiles += 1
    for clave, lista in guardar.items():
        if lista:
            dir_ventanas.mkdir(parents=True, exist_ok=True)
            np.save(dir_ventanas / f"{fila['subject_id']}_{clave}.npy", np.stack(lista))
    if dir_senales is not None and senales["ecg"]:
        dir_senales.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dir_senales / f"{fila['subject_id']}.npz",
            ecg=np.stack(senales["ecg"]),
            ppg=np.stack(senales["ppg"]),
            win_index=np.asarray(senales["win_index"], dtype=np.int64),
            sbp_mmhg=np.asarray(senales["sbp"], dtype=np.float64),
            dbp_mmhg=np.asarray(senales["dbp"], dtype=np.float64),
            quality_flag=np.asarray(senales["quality_flag"], dtype=np.int64),
            fs=np.float64(FS_PULSEDB),
        )
    return n_escritas


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raiz-pulsedb", type=Path, required=True)
    p.add_argument(
        "--catalogo", type=Path, default=Path("data/processed/pulsedb_catalogo")
    )
    p.add_argument(
        "--tabla-correspondencia",
        type=Path,
        default=Path("data/metadata/tabla_correspondencia_RESTRINGIDA.csv"),
    )
    p.add_argument("--out", type=Path, default=Path("data/processed/pulsedb_muestra"))
    p.add_argument(
        "--particion", type=Path, default=Path("data/processed/pulsedb_particion")
    )
    p.add_argument("--n-por-fuente", type=int, default=250)
    p.add_argument(
        "--k-ventanas", type=int, default=20, help="ventanas útiles por paciente"
    )
    p.add_argument(
        "--factor-intentos",
        type=int,
        default=3,
        help="ventanas revisadas como máximo = factor x k-ventanas",
    )
    p.add_argument("--frac-hipertensos", type=float, default=0.32)
    p.add_argument(
        "--sin-particion",
        action="store_true",
        help="sorteo anterior al azar sobre todo el catálogo (solo para reproducir)",
    )
    p.add_argument("--semilla", type=int, default=20260920)
    p.add_argument(
        "--tiempo-max", type=float, default=150.0, help="segundos por corrida"
    )
    p.add_argument(
        "--parte", type=int, default=0, help="índice de la parte (paralelismo)"
    )
    p.add_argument("--partes", type=int, default=1, help="número de partes en paralelo")
    p.add_argument(
        "--sin-senales",
        action="store_true",
        help="no guardar senales/<SUBJ>.npz (ECG y PPG crudos por sujeto)",
    )
    p.add_argument(
        "--max-errores-seguidos",
        type=int,
        default=10,
        help="aborta tras N errores de E/S seguidos (p. ej. cuota de Drive agotada)",
    )
    args = p.parse_args(argv)

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    corr = pd.read_csv(args.tabla_correspondencia)
    if args.sin_particion:
        sujetos = pd.read_csv(args.catalogo / "sujetos.csv")
        plan = seleccionar_sujetos(sujetos, corr, args.n_por_fuente, args.semilla)
    else:
        from src.ingestion.plan_muestreo import construir_plan, resumen_plan

        plan, faltantes = construir_plan(
            args.catalogo,
            args.particion,
            args.n_por_fuente,
            args.semilla,
            args.frac_hipertensos,
            min_segmentos=args.k_ventanas,
        )
        if args.parte == 0:
            cols = ["subject_id", "source", "particion", "estrato", "sbp_mediana"]
            plan[cols].to_csv(args.out / "plan_muestreo.csv", index=False)
            res = resumen_plan(plan) | {"faltantes": faltantes}
            (args.out / "plan_muestreo_resumen.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            for falta in faltantes:
                print(f"AVISO plan: {falta}", flush=True)
        plan = plan.merge(corr, on="subject_id", how="inner", sort=False)
    plan = plan.iloc[args.parte :: args.partes]
    ruta_csv = args.out / (
        "ventanas.csv" if args.partes == 1 else f"ventanas_p{args.parte}.csv"
    )
    encabezado = columnas_salida()
    columnas_feat = encabezado[len(COLUMNAS_BASE) :]
    hechos: set[str] = set()
    for previo in args.out.glob("ventanas*.csv"):
        with open(previo, newline="") as f_prev:
            primera = next(csv.reader(f_prev), None)
        if primera is not None and primera != encabezado:
            print(
                f"ERROR: {previo} tiene columnas de una versión anterior del "
                "pipeline (sin las características de ECG+PPG). Use otra carpeta "
                "--out o borre la muestra previa (FORZAR / --forzar) para rehacerla.",
                flush=True,
            )
            return 2
        try:
            hechos |= set(pd.read_csv(previo, usecols=["subject_id"])["subject_id"])
        except (pd.errors.EmptyDataError, ValueError):
            continue
    nuevo = not ruta_csv.exists()
    with open(ruta_csv, "a", newline="") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(encabezado)
        errores_seguidos = 0
        for _, fila in plan.iterrows():
            if fila["subject_id"] in hechos:
                continue
            if time.time() - t0 > args.tiempo_max:
                print("Tiempo agotado; relance para continuar.", flush=True)
                return 3
            nombre = str(fila["nombre_original_pulsedb"]).split("_")[0]
            ruta = args.raiz_pulsedb / "Segment_Files" / CARPETA_FUENTE[fila["source"]]
            rng = np.random.default_rng(
                [args.semilla, int(str(fila["subject_id"])[5:])]
            )
            try:
                n = procesar_sujeto(
                    ruta / f"{nombre}.mat",
                    fila,
                    args.k_ventanas,
                    rng,
                    w,
                    columnas_feat,
                    args.out / "ventanas_npy",
                    None if args.sin_senales else args.out / "senales",
                    factor_intentos=args.factor_intentos,
                )
            except (KeyError, TypeError, ValueError, OSError) as exc:
                print(f"ERROR {fila['subject_id']}: {exc!r}", flush=True)
                if isinstance(exc, OSError):
                    errores_seguidos += 1
                    if errores_seguidos >= args.max_errores_seguidos:
                        print(
                            f"ABORTADO: {errores_seguidos} errores de E/S seguidos. "
                            "Probable downloadQuotaExceeded en Drive; revise ~/rclone.log.",
                            flush=True,
                        )
                        return 4
                continue
            errores_seguidos = 0
            f.flush()
            hechos.add(fila["subject_id"])
            print(
                f"{fila['subject_id']} {fila['source']}: {n} ventanas "
                f"({len(hechos)}/{len(plan)}) {time.time() - t0:6.1f} s",
                flush=True,
            )
    print("Muestreo completo.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
