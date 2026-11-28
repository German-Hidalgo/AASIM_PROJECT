from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.poda_variables import pares_redundantes, podar
from src.features.recalculo_pat import DIR_SENALES, pat_de_ventana, ruta_npz
from src.modeling.abt import _sha256, escribir_manifiesto
from src.modeling.config import ABT_DIR

COLUMNAS_PAT_NUEVAS: tuple[str, ...] = (
    "feat_pat_pie_media_ms",
    "feat_pat_pie_sd_ms",
    "feat_pat_n_latidos",
    "feat_pat_valida",
)
CLAVE: list[str] = ["subject_id", "win_index"]


def _cargar_origen(abt_dir: Path, version: str) -> tuple[pd.DataFrame, Path, dict]:
    for nombre in (f"abt_manifest_v{version}.json", "abt_manifest.json"):
        ruta = abt_dir / nombre
        if not ruta.exists():
            continue
        man = json.loads(ruta.read_text(encoding="utf-8"))
        if str(man.get("version")) != version:
            continue
        archivo = abt_dir / man["archivo"]
        if _sha256(archivo) != man["sha256"]:
            raise ValueError(f"Huella de {archivo} no coincide con {ruta.name}.")
        return pd.read_csv(archivo), archivo, man
    raise FileNotFoundError(
        f"No hay manifiesto de la ABT v{version} en {abt_dir} "
        f"(abt_manifest.json ni abt_manifest_v{version}.json)."
    )


def _pat_paciente(args: tuple[str, list[int], str]) -> tuple[str, dict[int, dict], int]:
    sid, ventanas, dir_senales = args
    ruta = ruta_npz(sid, Path(dir_senales))
    if ruta is None:
        return sid, {}, len(ventanas)
    with np.load(ruta, allow_pickle=False) as z:
        ecg, ppg = z["ecg"], z["ppg"]
        idx = {int(w): j for j, w in enumerate(z["win_index"].astype(np.int64))}
        fs = float(z["fs"]) if "fs" in z.files else 125.0
    out: dict[int, dict] = {}
    faltan = 0
    for w in ventanas:
        j = idx.get(int(w))
        if j is None:
            faltan += 1
            continue
        out[int(w)] = pat_de_ventana(ecg[j], ppg[j], fs).caracteristicas
    return sid, out, faltan


def recalcular_pat(
    abt: pd.DataFrame, dir_senales: Path, procesos: int = 1
) -> tuple[pd.DataFrame, int]:
    tareas = [
        (str(sid), [int(w) for w in g["win_index"]], str(dir_senales))
        for sid, g in abt.groupby("subject_id", sort=True)
    ]
    filas: list[dict[str, Any]] = []
    sin_senal = 0
    if procesos > 1:
        with ProcessPoolExecutor(max_workers=procesos) as ex:
            resultados = ex.map(_pat_paciente, tareas, chunksize=4)
            for i, (sid, por_ventana, faltan) in enumerate(resultados, start=1):
                sin_senal += faltan
                filas += [{"subject_id": sid, "win_index": w, **f} for w, f in por_ventana.items()]
                if i % 50 == 0:
                    print(f"[regenerar_abt] {i}/{len(tareas)} pacientes", flush=True)
    else:
        for i, t in enumerate(tareas, start=1):
            sid, por_ventana, faltan = _pat_paciente(t)
            sin_senal += faltan
            filas += [{"subject_id": sid, "win_index": w, **f} for w, f in por_ventana.items()]
            if i % 50 == 0:
                print(f"[regenerar_abt] {i}/{len(tareas)} pacientes", flush=True)
    pat = pd.DataFrame(filas, columns=[*CLAVE, *COLUMNAS_PAT_NUEVAS])
    return pat, sin_senal


def verificar_mismas_ventanas(antes: pd.DataFrame, despues: pd.DataFrame) -> dict[str, Any]:
    clave_a = antes[[*CLAVE, "split"]].astype(str).reset_index(drop=True)
    clave_d = despues[[*CLAVE, "split"]].astype(str).reset_index(drop=True)
    if not clave_a.equals(clave_d):
        raise AssertionError("Las ventanas (subject_id+win_index+split) no coinciden.")
    ctx_a = [c for c in antes.columns if not c.startswith("feat_")]
    ctx_d = [c for c in despues.columns if not c.startswith("feat_")]
    if ctx_a != ctx_d:
        raise AssertionError(f"Columnas de contexto distintas: {ctx_a} vs {ctx_d}")
    for c in ctx_a:
        if not antes[c].reset_index(drop=True).equals(despues[c].reset_index(drop=True)):
            raise AssertionError(f"La columna de contexto {c!r} cambió.")
    return {
        "mismas_filas": True,
        "n_filas": len(despues),
        "n_pacientes": int(despues["subject_id"].nunique()),
        "pacientes_por_split": {
            str(k): int(v) for k, v in despues.groupby("split")["subject_id"].nunique().items()
        },
        "columnas_contexto_identicas": ctx_a,
    }


def regenerar(
    abt_dir: Path = ABT_DIR,
    dir_senales: Path = DIR_SENALES,
    version_origen: str = "1.1.0",
    version_destino: str = "1.2.0",
    procesos: int = 1,
) -> dict[str, Any]:
    abt_dir = Path(abt_dir)
    archivo_dest = abt_dir / f"abt_v{version_destino}.csv.gz"
    abt, archivo_origen, man_origen = _cargar_origen(abt_dir, version_origen)
    if archivo_dest.resolve() == archivo_origen.resolve():
        raise ValueError("La versión destino sobrescribiría la de origen.")
    abt = abt.sort_values(CLAVE, kind="stable").reset_index(drop=True)
    print(
        f"[regenerar_abt] origen {archivo_origen.name}: {len(abt)} ventanas, "
        f"{abt['subject_id'].nunique()} pacientes",
        flush=True,
    )

    pat, sin_senal = recalcular_pat(abt, dir_senales, procesos)
    viejas_pat = [c for c in abt.columns if c.startswith("feat_pat_")]
    nueva = abt.drop(columns=viejas_pat).merge(pat, on=CLAVE, how="left", validate="1:1")
    nueva["feat_pat_n_latidos"] = nueva["feat_pat_n_latidos"].fillna(0.0)
    nueva["feat_pat_valida"] = nueva["feat_pat_valida"].fillna(0.0)
    nueva, eliminadas = podar(nueva)

    feats = sorted(c for c in nueva.columns if c.startswith("feat_"))
    contexto = [c for c in abt.columns if not c.startswith("feat_")]
    nueva = nueva[contexto + feats]
    verificacion = verificar_mismas_ventanas(abt, nueva)

    dev_a = abt["split"].isin(["train", "val"])
    dev_n = nueva["split"].isin(["train", "val"])
    antes_valida = (
        float((pd.to_numeric(abt.loc[dev_a, "feat_pat_n_latidos"], errors="coerce") > 0).mean())
        if "feat_pat_n_latidos" in abt.columns
        else None
    )
    despues_valida = float((nueva.loc[dev_n, "feat_pat_valida"] == 1).mean())
    redundantes = pares_redundantes(nueva.loc[dev_n])

    abt_dir.mkdir(parents=True, exist_ok=True)
    nueva.to_csv(archivo_dest, index=False, compression="gzip")
    manifiesto = {
        "version": version_destino,
        "archivo": archivo_dest.name,
        "sha256": _sha256(archivo_dest),
        "n_filas": len(nueva),
        "n_columnas": int(nueva.shape[1]),
        "target": man_origen.get("target", "sbp_mmhg"),
        "grupos": man_origen.get("grupos", ["subject_id"]),
        "columnas_features": feats,
        "n_features": len(feats),
        "columnas_eliminadas": eliminadas,
        "columnas_nuevas": {
            "feat_pat_pie_media_ms": "PAT R -> pie del PPG (ms); incluye el retardo del equipo",
            "feat_pat_pie_sd_ms": "DE latido a latido de la PAT en la ventana (ms)",
            "feat_pat_n_latidos": "latidos R-pie pareados 1 a 1 alrededor de la moda del retardo (0.30-1.20 s)",
            "feat_pat_valida": "1 si n_latidos >= 4 y DE <= 30 ms; si no, media y DE = NaN",
        },
        "conteos_por_split": nueva["split"].value_counts().sort_index().to_dict(),
        "fecha": datetime.now(UTC).isoformat(),
        "verificacion_vs_origen": verificacion,
        "pat": {
            "fraccion_dev_con_pat_antes": antes_valida,
            "fraccion_dev_pat_valida_despues": despues_valida,
            "ventanas_sin_senal_npz": int(sin_senal),
        },
        "pares_redundantes_dev_rho_ge_0_95": redundantes,
        "procedencia": {
            "abt_origen": {archivo_origen.name: man_origen["sha256"]},
            "version_origen": version_origen,
            "senales": str(dir_senales),
            "metodo": "src.modeling.regenerar_abt (PAT recalculada desde senales/*.npz)",
            **{
                k: v
                for k, v in man_origen.get("procedencia", {}).items()
                if k in ("manifiesto_patient_wise", "certificado_patient_wise")
            },
        },
    }
    escribir_manifiesto(abt_dir, manifiesto)
    return manifiesto


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Regenera la ABT v1.2.0 (PAT corregida + poda).")
    p.add_argument("--abt-dir", type=Path, default=ABT_DIR)
    p.add_argument("--senales", type=Path, default=DIR_SENALES)
    p.add_argument("--origen", type=str, default="1.1.0")
    p.add_argument("--destino", type=str, default="1.2.0")
    p.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args(argv)
    man = regenerar(args.abt_dir, args.senales, args.origen, args.destino, args.procesos)
    print(
        json.dumps(
            {k: man[k] for k in ("version", "archivo", "n_filas", "n_features", "pat",
                                 "verificacion_vs_origen", "pares_redundantes_dev_rho_ge_0_95")},
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"[regenerar_abt] {len(man['columnas_eliminadas'])} columnas eliminadas; "
          f"manifiesto actualizado en {args.abt_dir / 'abt_manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
