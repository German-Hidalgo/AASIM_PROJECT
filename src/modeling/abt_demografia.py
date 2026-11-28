from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.features.poda_variables import pares_redundantes
from src.modeling.abt import _sha256, cargar_abt, escribir_manifiesto
from src.modeling.config import ABT_DIR
from src.modeling.regenerar_abt import verificar_mismas_ventanas

COL_EDAD = "feat_demo_edad"
COL_SEXO = "feat_demo_sexo_m"
VERSION_ORIGEN = "1.2.0"
VERSION_DESTINO = "1.3.0"


def anadir_demografia(abt: pd.DataFrame) -> pd.DataFrame:
    faltan = [c for c in ("age", "biological_sex") if c not in abt.columns]
    if faltan:
        raise ValueError(f"Faltan columnas de demografía en la ABT: {faltan}")
    edad = pd.to_numeric(abt["age"], errors="coerce").astype(float)
    if edad.isna().any():
        raise ValueError(
            f"'age' tiene {int(edad.isna().sum())} valor(es) NaN o no numéricos."
        )
    sexo = abt["biological_sex"]
    invalidos = sorted(set(sexo[~sexo.isin(["M", "F"])].astype(str)))
    if invalidos:
        raise ValueError(
            f"'biological_sex' solo admite 'M' o 'F'; valores no válidos: {invalidos}"
        )
    out = abt.copy()
    out[COL_EDAD] = edad.to_numpy()
    out[COL_SEXO] = (sexo == "M").astype(float).to_numpy()
    return out


def construir(abt_dir: Path = ABT_DIR) -> dict[str, Any]:
    abt_dir = Path(abt_dir)
    abt = cargar_abt(abt_dir, version=VERSION_ORIGEN)
    man_origen = json.loads(
        (abt_dir / f"abt_manifest_v{VERSION_ORIGEN}.json").read_text(encoding="utf-8")
    )

    nueva = anadir_demografia(abt)
    contexto = [c for c in nueva.columns if not c.startswith("feat_")]
    feats = sorted(c for c in nueva.columns if c.startswith("feat_"))
    nueva = nueva[contexto + feats]
    verificacion = verificar_mismas_ventanas(abt, nueva)

    redundantes = pares_redundantes(nueva[nueva["split"].isin(["train", "val"])])
    con_demo = [
        p for p in redundantes
        if str(p["a"]).startswith("feat_demo_") or str(p["b"]).startswith("feat_demo_")
    ]
    if con_demo:
        detalle = "; ".join(f"{p['a']} ~ {p['b']} (rho {p['rho_abs']:.3f})" for p in con_demo)
        raise ValueError(f"La demografía es redundante con otra variable: {detalle}")

    archivo = abt_dir / f"abt_v{VERSION_DESTINO}.csv.gz"
    nueva.to_csv(archivo, index=False, compression="gzip")
    manifiesto: dict[str, Any] = {
        "version": VERSION_DESTINO,
        "archivo": archivo.name,
        "sha256": _sha256(archivo),
        "n_filas": len(nueva),
        "n_columnas": int(nueva.shape[1]),
        "target": man_origen.get("target", "sbp_mmhg"),
        "grupos": man_origen.get("grupos", ["subject_id"]),
        "columnas_features": feats,
        "n_features": len(feats),
        "columnas_eliminadas": {},
        "columnas_nuevas": {
            COL_EDAD: "edad del paciente en años (PulseDB Subj_Age)",
            COL_SEXO: "1 = masculino, 0 = femenino (PulseDB Gender)",
        },
        "conteos_por_split": nueva["split"].value_counts().sort_index().to_dict(),
        "fecha": datetime.now(UTC).isoformat(),
        "verificacion_vs_origen": verificacion,
        "pares_redundantes_dev_rho_ge_0_95": redundantes,
        "procedencia": {
            "abt_origen": {f"abt_v{VERSION_ORIGEN}.csv.gz": man_origen["sha256"]},
            "version_origen": VERSION_ORIGEN,
            "metodo": "src.modeling.abt_demografia",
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
    p = argparse.ArgumentParser(description="ABT v1.3.0: edad y sexo como variables.")
    p.add_argument("--abt-dir", type=Path, default=ABT_DIR)
    args = p.parse_args(argv)
    origen = json.loads(
        (args.abt_dir / f"abt_manifest_v{VERSION_ORIGEN}.json").read_text(encoding="utf-8")
    )
    man = construir(args.abt_dir)
    vigente = json.loads((args.abt_dir / "abt_manifest.json").read_text(encoding="utf-8"))
    print(f"[abt_demografia] n_filas: {man['n_filas']}")
    print(
        f"[abt_demografia] n_features: {origen.get('n_features', len(origen['columnas_features']))}"
        f" (v{VERSION_ORIGEN}) -> {man['n_features']} (v{VERSION_DESTINO})"
    )
    print(f"[abt_demografia] columnas nuevas: {', '.join(man['columnas_nuevas'])}")
    print(f"[abt_demografia] versión vigente: {vigente['version']} ({vigente['archivo']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
