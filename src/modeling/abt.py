from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ABT_VERSION_DEFAULT = "1.2.0"

COLUMNAS_CONTEXTO: tuple[str, ...] = (
    "subject_id",
    "source",
    "biological_sex",
    "age",
    "win_index",
    "sbp_mmhg",
    "dbp_mmhg",
    "label_reason_code",
    "quality_flag",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _leer_csv_tolerante(path: Path) -> pd.DataFrame:
    lineas = path.read_text(encoding="utf-8").splitlines()
    n = len(lineas[0].split(","))
    limpias: list[list[str]] = [lineas[0].split(",")]
    malas = 0
    for ln in lineas[1:]:
        campos = ln.split(",")
        if len(campos) != n:
            malas += 1
            campos = campos[:n] + [""] * (n - len(campos))
        limpias.append(campos)
    if malas:
        print(
            f"[ABT] {path.name}: {malas} fila(s) con campos extra, "
            f"recortadas a {n} columnas",
            flush=True,
        )
    buf = io.StringIO()
    csv.writer(buf).writerows(limpias)
    buf.seek(0)
    return pd.read_csv(buf)


def _cargar_ventanas(muestra: Path) -> pd.DataFrame:
    if muestra.is_dir():
        archivos = sorted(muestra.glob("ventanas*.csv"))
        if not archivos:
            raise FileNotFoundError(f"No hay ventanas*.csv en {muestra}")
        df = pd.concat([_leer_csv_tolerante(a) for a in archivos], ignore_index=True)
    else:
        df = _leer_csv_tolerante(muestra)
    return df.drop_duplicates(subset=["subject_id", "win_index"]).sort_values(
        ["subject_id", "win_index"]
    )


def _cargar_desde_splits(splits_dir: Path, particion_dir: Path) -> pd.DataFrame:
    from src.partitioning.organizar_splits import PARTICIONES, verificar_splits

    verificar_splits(splits_dir, particion_dir)
    partes: list[pd.DataFrame] = []
    for particion in PARTICIONES:
        for csv_ruta in sorted((splits_dir / particion).glob("*/ventanas.csv")):
            df = _leer_csv_tolerante(csv_ruta)
            df["split"] = particion
            partes.append(df)
    if not partes:
        raise FileNotFoundError(f"No hay ventanas.csv dentro de {splits_dir}")
    df = pd.concat(partes, ignore_index=True)
    return df.drop_duplicates(subset=["subject_id", "win_index"]).sort_values(
        ["subject_id", "win_index"]
    )


def _cargar_particion(particion_dir: Path) -> dict[str, list[str]]:
    manifiesto = particion_dir / "manifiesto_patient_wise.json"
    with open(manifiesto, "r", encoding="utf-8") as f:
        datos = json.load(f)
    return datos["partitions"]


@dataclass(frozen=True)
class AbtVersion:
    version: str
    sha256: str
    n_filas: int
    n_columnas: int
    target: str
    grupos: tuple[str, ...]


def construir_abt(
    ventanas_csv: Path,
    particion_dir: Path,
    out_dir: Path,
    target: str = "sbp_mmhg",
    grupos: tuple[str, ...] = ("subject_id",),
    version: str = ABT_VERSION_DEFAULT,
    splits_dir: Path | None = None,
    podar_variables: bool = True,
) -> AbtVersion:
    out_dir.mkdir(parents=True, exist_ok=True)
    if splits_dir is not None:
        df = _cargar_desde_splits(Path(splits_dir), particion_dir)
    else:
        df = _cargar_ventanas(ventanas_csv)
        particiones = _cargar_particion(particion_dir)
        sujeto_a_split = {
            s: split for split, sujetos in particiones.items() for s in sujetos
        }
        df["split"] = df["subject_id"].map(sujeto_a_split)

    antes = len(df)
    df = df[df["quality_flag"] == 0]
    df = df[df[target].notna()]
    if len(df) < antes:
        print(
            f"[ABT] descartadas {antes - len(df)} ventanas "
            "(rechazadas por calidad o sin objetivo)",
            flush=True,
        )

    eliminadas: dict[str, str] = {}
    if podar_variables:
        from src.features.poda_variables import podar

        if "feat_pat_pie_media_ms" not in df.columns and any(
            c.startswith("feat_pat_") for c in df.columns
        ):
            raise ValueError(
                "Las ventanas tienen la PAT antigua (feat_pat_pico_*): la poda la "
                "eliminaría sin sustituirla. Regenere la ABT con la PAT corregida "
                "(python -m src.modeling.regenerar_abt) o use --sin-poda."
            )
        df, eliminadas = podar(df)

    feature_cols = sorted(c for c in df.columns if c.startswith("feat_"))
    contexto = [c for c in COLUMNAS_CONTEXTO if c in df.columns]
    columnas = (
        ["subject_id", "split"]
        + [c for c in contexto if c not in ("subject_id", "split")]
        + feature_cols
    )
    df = df[columnas].copy()

    archivo = out_dir / f"abt_v{version}.csv.gz"
    df.to_csv(archivo, index=False, compression="gzip")
    huella = _sha256(archivo)
    conteos = df["split"].value_counts().sort_index().to_dict()

    manifiesto_abt = {
        "version": version,
        "archivo": archivo.name,
        "sha256": huella,
        "n_filas": len(df),
        "n_columnas": df.shape[1],
        "target": target,
        "grupos": list(grupos),
        "columnas_features": feature_cols,
        "columnas_eliminadas": eliminadas,
        "conteos_por_split": conteos,
        "fecha": datetime.now(UTC).isoformat(),
        "procedencia": {
            "ventanas": (
                {
                    str(Path(splits_dir) / "indice.json"): _sha256(
                        Path(splits_dir) / "indice.json"
                    )
                }
                if splits_dir is not None
                else {
                    str(a): _sha256(a)
                    for a in sorted(ventanas_csv.iterdir())
                    if a.is_file() and a.suffix == ".csv"
                }
                if ventanas_csv.is_dir()
                else {str(ventanas_csv): _sha256(ventanas_csv)}
            ),
            "fuente": "carpetas_por_paciente" if splits_dir is not None else "muestra",
            "manifiesto_patient_wise": _sha256(
                particion_dir / "manifiesto_patient_wise.json"
            ),
            "certificado_patient_wise": _sha256(
                particion_dir / "certificado_patient_wise.json"
            ),
        },
    }
    escribir_manifiesto(out_dir, manifiesto_abt)
    return AbtVersion(
        version=version,
        sha256=huella,
        n_filas=len(df),
        n_columnas=df.shape[1],
        target=target,
        grupos=grupos,
    )


def escribir_manifiesto(out_dir: Path, manifiesto: dict) -> Path:
    out_dir = Path(out_dir)
    vigente = out_dir / "abt_manifest.json"
    if vigente.exists():
        previo = json.loads(vigente.read_text(encoding="utf-8"))
        v_prev = str(previo.get("version", ""))
        respaldo = out_dir / f"abt_manifest_v{v_prev}.json"
        if v_prev and v_prev != manifiesto["version"] and not respaldo.exists():
            respaldo.write_text(vigente.read_text(encoding="utf-8"), encoding="utf-8")
    texto = json.dumps(manifiesto, indent=2, ensure_ascii=False, sort_keys=True)
    vigente.write_text(texto, encoding="utf-8")
    (out_dir / f"abt_manifest_v{manifiesto['version']}.json").write_text(
        texto, encoding="utf-8"
    )
    return vigente


def cargar_abt(abt_dir: Path, version: str | None = None) -> pd.DataFrame:
    abt_dir = Path(abt_dir)
    manifiesto_path = abt_dir / (
        "abt_manifest.json" if version is None else f"abt_manifest_v{version}.json"
    )
    if not manifiesto_path.exists():
        raise FileNotFoundError(f"Manifiesto de ABT no encontrado en {abt_dir}")
    con_manifest = json.loads(manifiesto_path.read_text(encoding="utf-8"))
    archivo = abt_dir / con_manifest["archivo"]
    if not archivo.exists():
        raise FileNotFoundError(f"Archivo de ABT no encontrado: {archivo}")
    huella_real = _sha256(archivo)
    if huella_real != con_manifest["sha256"]:
        raise ValueError(
            f"Huella no coincide: {archivo} está alterado o truncado "
            f"(esperado {con_manifest['sha256'][:12]}…, real {huella_real[:12]}…)"
        )
    return pd.read_csv(archivo)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ventanas",
        type=Path,
        default=Path("data/processed/pulsedb_muestra"),
        help="CSV de ventanas o directorio con ventanas*.csv",
    )
    p.add_argument(
        "--particion",
        type=Path,
        default=Path("data/processed/pulsedb_particion"),
    )
    p.add_argument(
        "--splits",
        type=Path,
        default=Path("data/splits"),
        help="carpetas train/val/test por paciente (se usan si existen)",
    )
    p.add_argument(
        "--sin-splits",
        action="store_true",
        help="ignora las carpetas y usa --ventanas + manifiesto (modo anterior)",
    )
    p.add_argument("--out", type=Path, default=Path("data/processed/pulsedb_abt"))
    p.add_argument("--target", type=str, default="sbp_mmhg")
    p.add_argument(
        "--grupos",
        type=str,
        default="subject_id",
        help="Columnas de agrupación separadas por coma",
    )
    p.add_argument("--version", type=str, default=ABT_VERSION_DEFAULT)
    p.add_argument(
        "--sin-poda",
        action="store_true",
        help="no aplica la poda de variables de la v1.2.0 (reproducir ABT antiguas)",
    )
    args = p.parse_args(argv)
    grupos = tuple(g.strip() for g in args.grupos.split(",") if g.strip())
    usar_splits = not args.sin_splits and (args.splits / "train").is_dir()
    print(
        "[ABT] fuente: "
        + (
            f"carpetas por paciente en {args.splits}"
            if usar_splits
            else str(args.ventanas)
        ),
        flush=True,
    )
    version = construir_abt(
        args.ventanas,
        args.particion,
        args.out,
        target=args.target,
        grupos=grupos,
        version=args.version,
        splits_dir=args.splits if usar_splits else None,
        podar_variables=not args.sin_poda,
    )
    print(json.dumps(asdict(version), indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
