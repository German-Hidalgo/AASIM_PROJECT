from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "results" / "imagenes_globales"
EXTENSIONES = {".png", ".svg", ".jpg", ".jpeg"}
MAX_BYTES_TABLA = 2_000_000
MAX_FILAS_TABLA = 30
MAX_COLS_TABLA = 16

FUENTES: tuple[tuple[str, Path, bool, bool], ...] = (
    ("fase1_diseno", RAIZ / "reports", False, False),
    ("fase2_datos", RAIZ / "figures", True, True),
    ("fase3_modelado", RAIZ / "results" / "modeling" / "fase3", True, True),
    ("fase4_evaluacion", RAIZ / "results" / "evaluation" / "fase4", True, True),
    ("fase5_decision", RAIZ / "results" / "evaluation" / "fase5", True, True),
)


def _referencia_por_defecto() -> float | None:
    cert = RAIZ / "data" / "splits" / "certificado_carpetas.json"
    return cert.stat().st_mtime if cert.exists() else None


def _fmt(v: object) -> str:
    if isinstance(v, float):
        if v != v:
            return ""
        return f"{v:.4g}"
    texto = str(v)
    return texto if len(texto) <= 28 else texto[:27] + "…"


def tabla_a_png(csv: Path, png: Path) -> bool:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    if csv.stat().st_size > MAX_BYTES_TABLA:
        return False
    try:
        df = pd.read_csv(csv)
    except Exception:
        return False
    if df.empty:
        return False
    n_filas, n_cols = df.shape
    vista = df.iloc[:MAX_FILAS_TABLA, :MAX_COLS_TABLA]
    celdas = [[_fmt(v) for v in fila] for fila in vista.itertuples(index=False)]
    ancho = min(2.0 + 1.6 * vista.shape[1], 24.0)
    alto = 1.4 + 0.32 * (len(celdas) + 1)
    fig, ax = plt.subplots(figsize=(ancho, alto))
    ax.axis("off")
    t = ax.table(
        cellText=celdas,
        colLabels=[_fmt(c) for c in vista.columns],
        loc="center",
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1.0, 1.25)
    for (r, _c), celda in t.get_celld().items():
        celda.set_edgecolor("#cbd5e0")
        if r == 0:
            celda.set_facecolor("#2b6cb0")
            celda.set_text_props(color="white", weight="bold")
        elif r % 2 == 0:
            celda.set_facecolor("#edf2f7")
    titulo = csv.name
    if n_filas > MAX_FILAS_TABLA or n_cols > MAX_COLS_TABLA:
        titulo += (
            f"  (se muestran {vista.shape[0]} de {n_filas} filas y "
            f"{vista.shape[1]} de {n_cols} columnas)"
        )
    ax.set_title(titulo, fontsize=10, fontweight="bold", pad=8)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def recolectar(destino: Path = DESTINO, desde: float | None = None) -> list[dict]:
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir(parents=True)
    inventario: list[dict] = []
    for carpeta, origen, recursivo, revisar in FUENTES:
        if not origen.is_dir():
            continue
        patron = origen.rglob("*") if recursivo else origen.glob("*")
        for f in sorted(patron):
            if not f.is_file() or destino in f.parents:
                continue
            ext = f.suffix.lower()
            if ext not in EXTENSIONES and ext != ".csv":
                continue
            rel = f.relative_to(origen)
            nombre = "__".join(rel.parts)
            if ext == ".csv":
                if f.stat().st_size > MAX_BYTES_TABLA:
                    continue
                tablas = destino / carpeta / "tablas"
                tablas.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, tablas / nombre)
                png = tablas / (Path(nombre).stem + ".png")
                if not tabla_a_png(f, png):
                    continue
                nombre = f"tablas/{png.name}"
            else:
                copia = destino / carpeta / nombre
                copia.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, copia)
            mtime = f.stat().st_mtime
            inventario.append(
                {
                    "fase": carpeta,
                    "archivo": nombre,
                    "origen": (
                        f.relative_to(RAIZ) if f.is_relative_to(RAIZ) else f
                    ).as_posix(),
                    "fecha": datetime.fromtimestamp(mtime),
                    "kb": f.stat().st_size / 1024,
                    "desactualizada": bool(
                        revisar and desde is not None and mtime < desde
                    ),
                }
            )
    return inventario


def escribir_indice(inventario: list[dict], destino: Path, desde: float | None) -> Path:
    lineas = [
        "# Imágenes globales del proyecto AASIM",
        "",
        f"Generado: {datetime.now():%Y-%m-%d %H:%M:%S} · {len(inventario)} imágenes.",
    ]
    if desde is not None:
        lineas.append(
            f"Referencia de frescura: {datetime.fromtimestamp(desde):%Y-%m-%d %H:%M:%S} "
            "(las imágenes de Fases 2-5 anteriores a esta fecha se marcan DESACTUALIZADA)."
        )
    viejas = [i for i in inventario if i["desactualizada"]]
    lineas += ["", f"**Desactualizadas: {len(viejas)}**", ""]
    fase_actual = None
    for i in inventario:
        if i["fase"] != fase_actual:
            fase_actual = i["fase"]
            lineas += [
                "",
                f"## {fase_actual}",
                "",
                "| Imagen | Origen | Fecha | KB | Estado |",
                "|---|---|---|---:|---|",
            ]
        estado = "DESACTUALIZADA" if i["desactualizada"] else "ok"
        lineas.append(
            f"| {i['archivo']} | `{i['origen']}` | {i['fecha']:%Y-%m-%d %H:%M} | "
            f"{i['kb']:.0f} | {estado} |"
        )
    ruta = destino / "INDICE.md"
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Recolecta todas las imágenes del proyecto."
    )
    p.add_argument("--destino", type=Path, default=DESTINO)
    p.add_argument(
        "--desde",
        type=float,
        default=None,
        help="marca de tiempo (epoch s); por defecto, data/splits/certificado_carpetas.json",
    )
    args = p.parse_args(argv)
    desde = args.desde if args.desde is not None else _referencia_por_defecto()
    inventario = recolectar(args.destino, desde)
    indice = escribir_indice(inventario, args.destino, desde)
    por_fase: dict[str, int] = {}
    for i in inventario:
        por_fase[i["fase"]] = por_fase.get(i["fase"], 0) + 1
    print(f"[imagenes_globales] {len(inventario)} imágenes en {args.destino}")
    for fase, n in por_fase.items():
        print(f"  {fase:18s} {n}")
    viejas = [i for i in inventario if i["desactualizada"]]
    if viejas:
        print(f"  AVISO: {len(viejas)} imagen(es) no se regeneraron en esta corrida:")
        for i in viejas:
            print(f"    - {i['origen']}")
    print(f"[imagenes_globales] índice: {indice}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
