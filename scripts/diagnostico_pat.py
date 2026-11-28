from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.features.recalculo_pat import DIR_SENALES, iterar_paciente  # noqa: E402

MIN_FRACCION_VALIDA: float = 0.60
RANGO_MEDIANA_PAT_MS: tuple[float, float] = (450.0, 800.0)
MAX_DE_INTRA_MS: float = 30.0
MIN_VENTANAS_RHO: int = 5


def _contexto_pacientes(abt_v110: Path) -> pd.DataFrame:
    ctx = pd.read_csv(abt_v110, usecols=["subject_id", "source", "split"])
    return ctx.drop_duplicates("subject_id").set_index("subject_id")


def _fraccion_valida_antes(abt_v110: Path) -> float | None:
    try:
        d = pd.read_csv(abt_v110, usecols=["split", "feat_pat_n_latidos"])
    except ValueError:
        return None
    dev = d[d["split"].isin(["train", "val"])]
    return float((pd.to_numeric(dev["feat_pat_n_latidos"], errors="coerce") > 0).mean())


def diagnosticar(
    dir_senales: Path, contexto: pd.DataFrame, max_pacientes: int | None = None
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    dev = contexto[contexto["split"].isin(["train", "val"])]
    sujetos = sorted(dev.index.astype(str))
    if max_pacientes:
        sujetos = sujetos[:max_pacientes]
    por_paciente: list[dict[str, Any]] = []
    retardos_fuente: dict[str, list[float]] = {}
    for i, sid in enumerate(sujetos, start=1):
        ruta = Path(dir_senales) / f"{sid}.npz"
        if not ruta.exists():
            continue
        fuente = str(dev.loc[sid, "source"])
        filas = []
        retardos: list[float] = []
        for win, sbp, pv in iterar_paciente(ruta):
            filas.append({"win_index": win, "sbp": sbp, **pv.caracteristicas})
            retardos.extend(pv.retardos_ms.tolist())
        if not filas:
            continue
        d = pd.DataFrame(filas)
        validas = d[d["feat_pat_valida"] == 1]
        rho = float("nan")
        if len(validas) >= MIN_VENTANAS_RHO and validas["sbp"].nunique() > 1:
            rho = float(
                validas["feat_pat_pie_media_ms"].corr(validas["sbp"], method="spearman")
            )
        a = np.asarray(retardos, dtype=float)
        por_paciente.append(
            {
                "subject_id": sid,
                "source": fuente,
                "split": str(dev.loc[sid, "split"]),
                "n_ventanas": len(d),
                "n_validas": len(validas),
                "fraccion_valida": float(len(validas) / len(d)),
                "retardo_mediano_ms": float(np.median(a)) if a.size else None,
                "retardo_de_ms": float(np.std(a, ddof=1)) if a.size > 1 else None,
                "de_intra_ventana_mediana_ms": (
                    float(validas["feat_pat_pie_sd_ms"].median()) if len(validas) else None
                ),
                "rho_pat_pas": None if np.isnan(rho) else rho,
            }
        )
        retardos_fuente.setdefault(fuente, []).extend(retardos)
        if i % 50 == 0:
            print(f"[diagnostico_pat] {i}/{len(sujetos)} pacientes", flush=True)
    return por_paciente, retardos_fuente


def resumir(por_paciente: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(por_paciente)
    if df.empty:
        raise ValueError("No se procesó ningún paciente: revise --senales y la ABT.")

    def _bloque(g: pd.DataFrame) -> dict[str, Any]:
        rho = g["rho_pat_pas"].dropna()
        return {
            "n_pacientes": len(g),
            "n_ventanas": int(g["n_ventanas"].sum()),
            "fraccion_ventanas_validas": float(g["n_validas"].sum() / g["n_ventanas"].sum()),
            "mediana_retardo_ms": float(g["retardo_mediano_ms"].median()),
            "p25_retardo_ms": float(g["retardo_mediano_ms"].quantile(0.25)),
            "p75_retardo_ms": float(g["retardo_mediano_ms"].quantile(0.75)),
            "de_entre_pacientes_ms": float(g["retardo_mediano_ms"].std(ddof=1)),
            "de_intra_paciente_mediana_ms": float(g["retardo_de_ms"].median()),
            "de_intra_ventana_mediana_ms": float(g["de_intra_ventana_mediana_ms"].median()),
            "n_pacientes_con_rho": len(rho),
            "rho_mediana": float(rho.median()) if len(rho) else None,
            "fraccion_rho_negativa": float((rho < 0).mean()) if len(rho) else None,
        }

    por_fuente = {str(f): _bloque(g) for f, g in df.groupby("source")}
    total = _bloque(df)
    criterios = {
        "fraccion_valida_ge_60": total["fraccion_ventanas_validas"] >= MIN_FRACCION_VALIDA,
        "mediana_pat_por_fuente_en_rango": all(
            RANGO_MEDIANA_PAT_MS[0] <= b["mediana_retardo_ms"] <= RANGO_MEDIANA_PAT_MS[1]
            for b in por_fuente.values()
        ),
        "de_intra_mediana_le_30": total["de_intra_paciente_mediana_ms"] <= MAX_DE_INTRA_MS,
        "rho_mediana_negativa": total["rho_mediana"] is not None and total["rho_mediana"] < 0,
    }
    return {
        "global": total,
        "por_fuente": por_fuente,
        "criterios_aceptacion": {k: bool(v) for k, v in criterios.items()},
        "cumple_todo": bool(all(criterios.values())),
    }


def histogramas(retardos_fuente: dict[str, list[float]], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rutas = []
    for fuente, valores in sorted(retardos_fuente.items()):
        a = np.asarray(valores, dtype=float)
        if a.size == 0:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(a, bins=np.arange(0, 1201, 20), color="#4C72B0", alpha=0.85)
        ax.axvspan(200, 300, color="#55A868", alpha=0.15, label="PAT fisiológica 200-300 ms")
        ax.axvspan(100, 600, fill=False, hatch="//", edgecolor="#C44E52", lw=0,
                   label="ventana antigua 100-600 ms")
        ax.axvline(float(np.median(a)), color="k", ls="--",
                   label=f"mediana {np.median(a):.0f} ms")
        ax.set_xlabel("Retardo onda R -> pie del PPG (ms)")
        ax.set_ylabel("Latidos")
        ax.set_title(f"{fuente}: retardo R -> pie (n = {a.size} latidos)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        ruta = out_dir / f"diagnostico_pat_{fuente}.png"
        fig.savefig(ruta, dpi=150)
        plt.close(fig)
        rutas.append(ruta)
    return rutas


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Diagnóstico de la PAT corregida (Tarea 1).")
    p.add_argument("--senales", type=Path, default=RAIZ / DIR_SENALES)
    p.add_argument(
        "--abt-v110",
        type=Path,
        default=RAIZ / "data/processed/pulsedb_abt/abt_v1.1.0.csv.gz",
        help="ABT anterior: aporta fuente/partición y el %% válido de antes",
    )
    p.add_argument("--out", type=Path, default=RAIZ / "results/modeling/fase3")
    p.add_argument("--max-pacientes", type=int, default=None)
    args = p.parse_args(argv)

    contexto = _contexto_pacientes(args.abt_v110)
    por_paciente, retardos = diagnosticar(args.senales, contexto, args.max_pacientes)
    resumen = resumir(por_paciente)
    resumen["fraccion_valida_antes_v110"] = _fraccion_valida_antes(args.abt_v110)
    resumen["nota"] = (
        "La PAT absoluta incluye el retardo del equipo (constante por paciente/monitor); "
        "solo se interpreta su variación dentro del paciente. Solo pacientes de "
        "desarrollo (train+val); el test no se usa (R4)."
    )
    args.out.mkdir(parents=True, exist_ok=True)
    resumen["histogramas"] = [str(r.name) for r in histogramas(retardos, args.out)]
    resumen["por_paciente"] = por_paciente
    destino = args.out / "diagnostico_pat.json"
    destino.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    g = resumen["global"]
    print(json.dumps({k: v for k, v in resumen.items() if k != "por_paciente"},
                     indent=2, ensure_ascii=False))
    print(
        f"[diagnostico_pat] válidas {100 * g['fraccion_ventanas_validas']:.1f} % "
        f"(antes {100 * (resumen['fraccion_valida_antes_v110'] or float('nan')):.1f} %) · "
        f"ρ mediana {g['rho_mediana']} · cumple todo: {resumen['cumple_todo']}"
    )
    print(f"[diagnostico_pat] guardado en {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
