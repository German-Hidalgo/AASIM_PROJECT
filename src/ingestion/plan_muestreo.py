from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PARTICIONES: tuple[str, ...] = ("train", "val", "test")
RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)
FUENTES: tuple[str, ...] = ("MIMIC", "VitalDB")
BORDES_PAS: tuple[float, ...] = (0.0, 100.0, 120.0, 140.0, 160.0, np.inf)
ESTRATOS: tuple[str, ...] = ("<100", "100-119", "120-139", "140-159", ">=160")
HIPERTENSOS: tuple[str, ...] = ("140-159", ">=160")
NO_HIPERTENSOS: tuple[str, ...] = ("<100", "100-119", "120-139")
FRAC_HIPERTENSOS: float = 0.32
DIF_MEDIA_PAS_MAX: float = 3.0
FRAC_HIPERTENSOS_MIN: float = 0.20
N_HIPERTENSOS_MIN: int = 150
N_TRAIN_MIN: int = 250


def repartir(total: int, fracciones: np.ndarray) -> np.ndarray:
    f = np.asarray(fracciones, dtype=float)
    f = f / f.sum() if f.sum() > 0 else np.full(f.size, 1.0 / f.size)
    bruto = total * f
    base = np.floor(bruto).astype(int)
    faltan = total - int(base.sum())
    orden = np.argsort(-(bruto - base), kind="stable")
    base[orden[:faltan]] += 1
    return base


def estrato_pas(sbp: pd.Series) -> pd.Series:
    return pd.cut(sbp, BORDES_PAS, labels=ESTRATOS, right=False).astype(str)


def fracciones_objetivo(
    catalogo_fuente: pd.DataFrame, frac_hipertensos: float = FRAC_HIPERTENSOS
) -> dict[str, float]:
    conteo = catalogo_fuente["estrato"].value_counts()
    out: dict[str, float] = {}
    for grupo, total in (
        (HIPERTENSOS, frac_hipertensos),
        (NO_HIPERTENSOS, 1.0 - frac_hipertensos),
    ):
        n = np.array([conteo.get(e, 0) for e in grupo], dtype=float)
        p = n / n.sum() if n.sum() > 0 else np.full(len(grupo), 1.0 / len(grupo))
        out |= {e: float(total * pi) for e, pi in zip(grupo, p, strict=True)}
    return out


def plan_por_particion(
    sujetos: pd.DataFrame,
    asignacion: dict[str, str],
    n_por_fuente: int,
    semilla: int,
    frac_hipertensos: float = FRAC_HIPERTENSOS,
    min_segmentos: int = 1,
    ratios: tuple[float, float, float] = RATIOS,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    df = sujetos.copy()
    df["subject_id"] = df["subject_id"].astype(str)
    df["particion"] = df["subject_id"].map(asignacion)
    df = df[df["particion"].isin(PARTICIONES)]
    if "n_segments" in df.columns:
        df = df[df["n_segments"] >= min_segmentos]
    df["estrato"] = estrato_pas(df["sbp_mediana"])
    df = df.sort_values("subject_id").reset_index(drop=True)

    elegidos: list[pd.DataFrame] = []
    faltantes: list[dict[str, Any]] = []
    for i_f, fuente in enumerate(FUENTES):
        de_fuente = df[df["source"] == fuente]
        if de_fuente.empty:
            continue
        objetivo = fracciones_objetivo(de_fuente, frac_hipertensos)
        n_part = repartir(n_por_fuente, np.asarray(ratios))
        for i_p, (particion, n_p) in enumerate(zip(PARTICIONES, n_part, strict=True)):
            pool = de_fuente[de_fuente["particion"] == particion]
            cuotas = dict(
                zip(
                    ESTRATOS,
                    repartir(int(n_p), np.array([objetivo[e] for e in ESTRATOS])),
                    strict=True,
                )
            )
            rng = np.random.default_rng([semilla, i_f, i_p])
            barajado = {
                e: pool[pool["estrato"] == e].sample(
                    frac=1.0, random_state=int(rng.integers(2**31))
                )
                for e in ESTRATOS
            }
            tomados = {e: min(cuotas[e], len(barajado[e])) for e in ESTRATOS}
            for grupo in (HIPERTENSOS, NO_HIPERTENSOS):
                deficit = sum(cuotas[e] - tomados[e] for e in grupo)
                for e in grupo:
                    extra = min(deficit, len(barajado[e]) - tomados[e])
                    tomados[e] += extra
                    deficit -= extra
                if deficit > 0:
                    faltantes.append(
                        {
                            "fuente": fuente,
                            "particion": particion,
                            "grupo": "hipertensos"
                            if grupo == HIPERTENSOS
                            else "no_hipertensos",
                            "faltan": int(deficit),
                        }
                    )
            for e in ESTRATOS:
                elegidos.append(barajado[e].iloc[: tomados[e]])

    if not elegidos:
        return df.iloc[0:0], faltantes
    plan = pd.concat(elegidos, ignore_index=True)
    rng = np.random.default_rng([semilla, 99])
    plan = plan.sample(frac=1.0, random_state=int(rng.integers(2**31)))
    grupo = plan.groupby(["source", "particion"])
    plan["_orden"] = (grupo.cumcount() + 0.5) / grupo["subject_id"].transform("size")
    plan = plan.sort_values(["_orden", "source", "particion"], kind="stable")
    return plan.drop(columns="_orden").reset_index(drop=True), faltantes


def resumen_plan(plan: pd.DataFrame) -> dict[str, Any]:
    por: dict[str, Any] = {}
    for particion in PARTICIONES:
        p = plan[plan["particion"] == particion]
        if p.empty:
            por[particion] = {"n_pacientes": 0}
            continue
        sbp = p["sbp_mediana"].astype(float)
        por[particion] = {
            "n_pacientes": len(p),
            "por_fuente": {k: int(v) for k, v in p["source"].value_counts().items()},
            "pas_media": round(float(sbp.mean()), 2),
            "pas_de": round(float(sbp.std(ddof=1)), 2) if len(p) > 1 else None,
            "pct_pas_140": round(100 * float((sbp >= 140).mean()), 1),
            "pct_pas_130": round(100 * float((sbp >= 130).mean()), 1),
            "n_pas_140": int((sbp >= 140).sum()),
            "por_estrato": {e: int((p["estrato"] == e).sum()) for e in ESTRATOS},
        }
    media_tr = por["train"].get("pas_media")
    difs = {
        k: (
            round(abs(por[k]["pas_media"] - media_tr), 2)
            if por[k].get("pas_media") is not None and media_tr is not None
            else None
        )
        for k in ("val", "test")
    }
    ok_media = all(d is not None and d <= DIF_MEDIA_PAS_MAX for d in difs.values())
    ok_hiper = all(
        por[k].get("pct_pas_140", 0) >= 100 * FRAC_HIPERTENSOS_MIN for k in PARTICIONES
    )
    n_hiper = int((plan["sbp_mediana"] >= 140).sum()) if len(plan) else 0
    n_train = int(por["train"].get("n_pacientes", 0))
    return {
        "n_pacientes": len(plan),
        "n_hipertensos": n_hiper,
        "por_particion": por,
        "diferencia_pas_media_vs_train": difs,
        "cumple": {
            "pas_media_val_test_a_<=_3_mmHg": ok_media,
            "hipertensos_>=_20pct_por_particion": ok_hiper,
            "hipertensos_>=_150": n_hiper >= N_HIPERTENSOS_MIN,
            "train_>=_250_pacientes": n_train >= N_TRAIN_MIN,
        },
    }


def cargar_asignacion(particion_dir: Path) -> dict[str, str]:
    ruta = Path(particion_dir) / "manifiesto_patient_wise.json"
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}: ejecute antes el paso 'particiones' de la Fase 2."
        )
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    return {str(s): p for p, ids in datos["partitions"].items() for s in ids}


def construir_plan(
    catalogo: Path,
    particion_dir: Path,
    n_por_fuente: int,
    semilla: int,
    frac_hipertensos: float = FRAC_HIPERTENSOS,
    min_segmentos: int = 1,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    from src.partitioning.partition_pulsedb import preparar_sujetos

    sujetos = preparar_sujetos(Path(catalogo))
    return plan_por_particion(
        sujetos,
        cargar_asignacion(particion_dir),
        n_por_fuente,
        semilla,
        frac_hipertensos,
        min_segmentos,
    )


def imprimir_resumen(res: dict[str, Any], faltantes: list[dict[str, Any]]) -> None:
    print(
        f"[plan] {res['n_pacientes']} pacientes · {res['n_hipertensos']} con PAS "
        "mediana >= 140"
    )
    print(
        "[plan] partición · pacientes · MIMIC/VitalDB · PAS media ± DE · >=140 · >=130"
    )
    for k, v in res["por_particion"].items():
        if not v.get("n_pacientes"):
            print(f"    {k:5s} sin pacientes")
            continue
        f = v["por_fuente"]
        print(
            f"    {k:5s} {v['n_pacientes']:4d} · {f.get('MIMIC', 0)}/{f.get('VitalDB', 0)}"
            f" · {v['pas_media']:6.1f} ± {v['pas_de']} · {v['pct_pas_140']:5.1f} % "
            f"({v['n_pas_140']}) · {v['pct_pas_130']:5.1f} %"
        )
        print(f"          estratos {v['por_estrato']}")
    print(
        f"[plan] diferencia de PAS media frente a train: {res['diferencia_pas_media_vs_train']}"
    )
    for f in faltantes:
        print(
            f"[plan] AVISO: faltan {f['faltan']} {f['grupo']} en "
            f"{f['fuente']}/{f['particion']}"
        )
    print(f"[plan] cumple: {res['cumple']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Paso 2: plan de muestreo por partición y estrato (simulación)"
    )
    p.add_argument(
        "--catalogo", type=Path, default=Path("data/processed/pulsedb_catalogo")
    )
    p.add_argument(
        "--particion", type=Path, default=Path("data/processed/pulsedb_particion")
    )
    p.add_argument("--n-por-fuente", type=int, default=250)
    p.add_argument("--k-ventanas", type=int, default=20)
    p.add_argument("--frac-hipertensos", type=float, default=FRAC_HIPERTENSOS)
    p.add_argument("--semilla", type=int, default=20260920)
    p.add_argument(
        "--out", type=Path, default=Path("data/processed/pulsedb_plan_simulado")
    )
    args = p.parse_args(argv)
    plan, faltantes = construir_plan(
        args.catalogo,
        args.particion,
        args.n_por_fuente,
        args.semilla,
        args.frac_hipertensos,
        min_segmentos=args.k_ventanas,
    )
    res = resumen_plan(plan)
    res["faltantes"] = faltantes
    imprimir_resumen(res, faltantes)
    args.out.mkdir(parents=True, exist_ok=True)
    cols = ["subject_id", "source", "particion", "estrato", "sbp_mediana", "Subj_Age"]
    plan[[c for c in cols if c in plan.columns]].to_csv(
        args.out / "plan_muestreo.csv", index=False
    )
    (args.out / "plan_muestreo_resumen.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[plan] escrito en {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
