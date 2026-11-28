from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocessing.transformations import DataLeakageError

PARTICIONES: tuple[str, ...] = ("train", "val", "test")
ARCHIVO_INDICE = "indice.json"
ARCHIVO_CERTIFICADO = "certificado_carpetas.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def cargar_manifiesto(particion_dir: Path) -> dict[str, str]:
    ruta = Path(particion_dir) / "manifiesto_patient_wise.json"
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    mapa: dict[str, str] = {}
    for particion, sujetos in datos["partitions"].items():
        for s in sujetos:
            if s in mapa and mapa[s] != particion:
                raise DataLeakageError(
                    f"El manifiesto asigna {s} a {mapa[s]} y a {particion}"
                )
            mapa[str(s)] = particion
    return mapa


def organizar(
    muestra_dir: Path,
    particion_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    from src.modeling.abt import _cargar_ventanas

    muestra_dir, out_dir = Path(muestra_dir), Path(out_dir)
    ventanas = _cargar_ventanas(muestra_dir)
    ventanas["subject_id"] = ventanas["subject_id"].astype(str)
    mapa = cargar_manifiesto(particion_dir)

    sin_asignar = sorted(set(ventanas["subject_id"]) - set(mapa))
    if sin_asignar:
        raise DataLeakageError(
            f"{len(sin_asignar)} paciente(s) de la muestra no están en el manifiesto "
            f"(p. ej. {sin_asignar[:3]}); rehaga la partición antes de organizar."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for particion in PARTICIONES:
        shutil.rmtree(out_dir / particion, ignore_errors=True)
    for nombre in (ARCHIVO_INDICE, ARCHIVO_CERTIFICADO):
        (out_dir / nombre).unlink(missing_ok=True)

    dir_senales = muestra_dir / "senales"
    asignacion: dict[str, str] = {}
    resumen: dict[str, dict[str, int]] = {}
    huellas: dict[str, str] = {}
    for particion in PARTICIONES:
        base = out_dir / particion
        base.mkdir(parents=True, exist_ok=True)
        sujetos = sorted(
            s for s in ventanas["subject_id"].unique() if mapa[s] == particion
        )
        n_ventanas = n_aceptadas = n_con_senales = 0
        for sujeto in sujetos:
            carpeta = base / sujeto
            carpeta.mkdir()
            filas = ventanas[ventanas["subject_id"] == sujeto]
            csv_ruta = carpeta / "ventanas.csv"
            filas.to_csv(csv_ruta, index=False)
            huellas[f"{particion}/{sujeto}/ventanas.csv"] = _sha256(csv_ruta)
            npz = dir_senales / f"{sujeto}.npz"
            if npz.exists():
                shutil.copy2(npz, carpeta / "senales.npz")
                n_con_senales += 1
            asignacion[sujeto] = particion
            n_ventanas += len(filas)
            if "quality_flag" in filas:
                n_aceptadas += int((filas["quality_flag"] == 0).sum())
        (base / "pacientes.txt").write_text(
            "".join(f"{s}\n" for s in sujetos), encoding="utf-8"
        )
        resumen[particion] = {
            "n_pacientes": len(sujetos),
            "n_ventanas": n_ventanas,
            "n_ventanas_aceptadas": n_aceptadas,
            "n_pacientes_con_senales": n_con_senales,
        }

    indice = {
        "fecha": datetime.now(UTC).isoformat(),
        "origen_muestra": str(muestra_dir),
        "manifiesto_sha256": _sha256(
            Path(particion_dir) / "manifiesto_patient_wise.json"
        ),
        "resumen": resumen,
        "asignacion": asignacion,
        "huellas_ventanas_csv": huellas,
    }
    (out_dir / ARCHIVO_INDICE).write_text(
        json.dumps(indice, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    certificado = verificar_splits(out_dir, particion_dir)
    (out_dir / ARCHIVO_CERTIFICADO).write_text(
        json.dumps(certificado, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return indice


def verificar_splits(
    splits_dir: Path, particion_dir: Path | None = None
) -> dict[str, Any]:
    splits_dir = Path(splits_dir)
    pacientes: dict[str, set[str]] = {}
    errores: list[str] = []
    for particion in PARTICIONES:
        base = splits_dir / particion
        if not base.is_dir():
            errores.append(f"falta la carpeta {base}")
            pacientes[particion] = set()
            continue
        pacientes[particion] = {d.name for d in base.iterdir() if d.is_dir()}
        for sujeto in sorted(pacientes[particion]):
            csv_ruta = base / sujeto / "ventanas.csv"
            if not csv_ruta.exists():
                errores.append(f"{particion}/{sujeto}: falta ventanas.csv")
                continue
            ids = set(
                pd.read_csv(csv_ruta, usecols=["subject_id"])["subject_id"].astype(str)
            )
            if ids != {sujeto}:
                errores.append(
                    f"{particion}/{sujeto}/ventanas.csv contiene otros pacientes: "
                    f"{sorted(ids - {sujeto})[:3]}"
                )

    intersecciones: dict[str, int] = {}
    for i, a in enumerate(PARTICIONES):
        for b in PARTICIONES[i + 1 :]:
            comun = pacientes[a] & pacientes[b]
            intersecciones[f"{a}&{b}"] = len(comun)
            if comun:
                errores.append(
                    f"pacientes en {a} y en {b} a la vez: {sorted(comun)[:5]}"
                )

    if particion_dir is not None:
        mapa = cargar_manifiesto(particion_dir)
        for particion, conjunto in pacientes.items():
            mal = sorted(s for s in conjunto if mapa.get(s) != particion)
            if mal:
                errores.append(
                    f"{len(mal)} paciente(s) en {particion}/ que el manifiesto asigna "
                    f"a otra partición: {mal[:3]}"
                )

    if errores:
        raise DataLeakageError(
            "Las carpetas de partición NO están aisladas:\n  - "
            + "\n  - ".join(errores)
        )
    return {
        "fecha": datetime.now(UTC).isoformat(),
        "n_pacientes": {p: len(s) for p, s in pacientes.items()},
        "intersecciones_pacientes": intersecciones,
        "contrastado_con_manifiesto": particion_dir is not None,
        "aislamiento_ok": True,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--muestra", type=Path, default=Path("data/processed/pulsedb_muestra")
    )
    p.add_argument(
        "--particion", type=Path, default=Path("data/processed/pulsedb_particion")
    )
    p.add_argument("--out", type=Path, default=Path("data/splits"))
    p.add_argument(
        "--solo-verificar",
        action="store_true",
        help="no reescribe nada: solo comprueba las carpetas existentes",
    )
    p.add_argument(
        "--sin-balance",
        action="store_true",
        help="No exigir el criterio de balance (solo diagnóstico).",
    )
    args = p.parse_args(argv)
    try:
        if args.solo_verificar:
            cert = verificar_splits(args.out, args.particion)
            print(json.dumps(cert, indent=2, ensure_ascii=False))
            return 0
        indice = organizar(args.muestra, args.particion, args.out)
        from src.partitioning.balance_splits import (
            DesbalanceParticionError,
            generar_reporte_balance,
        )

        try:
            generar_reporte_balance(
                args.out, args.out / "balance.json", exigir_criterio=not args.sin_balance
            )
        except DesbalanceParticionError as exc:
            print(f"ERROR de balance: {exc}", flush=True)
            return 1
    except DataLeakageError as exc:
        print(f"ERROR de aislamiento: {exc}", flush=True)
        return 1
    for particion, r in indice["resumen"].items():
        print(
            f"  {particion:5s} {r['n_pacientes']:4d} pacientes · "
            f"{r['n_ventanas']:6d} ventanas ({r['n_ventanas_aceptadas']} aceptadas) · "
            f"{r['n_pacientes_con_senales']} con señales ECG/PPG"
        )
    print(f"[splits] carpetas en {args.out} · aislamiento verificado", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
