from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import SEMILLA_DEFAULT, ConfigFase3
from src.modeling.experimento_papagei import (
    LIMITACION,
    N_COMPONENTES,
    cargar_embeddings,
    cruzar_desarrollo,
    ic_delta_auc_paciente,
    pcs_del_pliegue,
    tabla_paciente,  # noqa: F401
)
from src.modeling.pipeline import ajustar, construir_pipeline, transformar
from src.modeling.validacion_cruzada import (
    REJILLA_FPR,
    UMBRAL_HIPERTENSION,
    UMBRAL_HIPERTENSION_130,
    _metricas_clf,
    columnas_cv,
    etiquetas_clasificacion,
    modelos_clasificacion,
    pesos_por_paciente,
    pliegues_por_paciente,
)

RAIZ = Path(__file__).resolve().parents[2]
OUT_DIR = RAIZ / "results" / "modeling" / "cv10_papagei"
TAREAS: dict[str, float] = {"binaria": UMBRAL_HIPERTENSION, "binaria_130": UMBRAL_HIPERTENSION_130}
VARIANTES: tuple[str, ...] = ("sin_papagei", "con_papagei")
METRICAS: tuple[str, ...] = (
    "auc", "auc_paciente", "precision", "recall", "f1", "exactitud_balanceada",
)
MODELO_DECISION = "LightGBM-clf"
MODELOS_IC_AUC: tuple[str, ...] = ("LightGBM-clf", "RegresionLogistica")


def _auc_paciente(sujetos: np.ndarray, sbp: np.ndarray, p1: np.ndarray, umbral: float) -> float:
    from sklearn.metrics import roc_auc_score

    d = pd.DataFrame({"s": sujetos, "sbp": sbp, "p": p1}).groupby("s")
    y = (d["sbp"].median() >= umbral).astype(int)
    if y.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y, d["p"].mean()))


def evaluar(
    abt: pd.DataFrame,
    emb: pd.DataFrame,
    n_pliegues: int = 10,
    semilla: int = SEMILLA_DEFAULT,
    target: str = "sbp_mmhg",
) -> dict[str, Any]:
    from sklearn.base import clone
    from sklearn.metrics import roc_curve

    base, E = cruzar_desarrollo(abt, emb)
    assert not base["split"].eq("test").any(), "una fila de test llegó a la CV"
    cols = columnas_cv(base)
    sujetos = base["subject_id"].astype(str).to_numpy()
    y = base[target].to_numpy(dtype=float)
    win = base["win_index"].to_numpy()
    etiquetas = etiquetas_clasificacion(y)
    estrato = {s: int(np.median(y[sujetos == s]) >= UMBRAL_HIPERTENSION) for s in set(sujetos)}
    pliegues = pliegues_por_paciente(sujetos, estrato, n_pliegues, semilla)

    filas: list[dict[str, Any]] = []
    oof: list[pd.DataFrame] = []
    roc: dict[str, list[np.ndarray]] = {v: [] for v in VARIANTES}
    indices: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {v: [] for v in VARIANTES}
    n_cols: dict[str, int] = {}
    for i, (tr, te) in enumerate(pliegues):
        pipe = ajustar(construir_pipeline(tuple(cols)), base.loc[tr, cols])
        Xtr = transformar(pipe, base.loc[tr, cols]).to_numpy(float)
        Xte = transformar(pipe, base.loc[te, cols]).to_numpy(float)
        w = pesos_por_paciente(sujetos[tr])
        Ztr, Zte = pcs_del_pliegue(E[tr], E[te], semilla + i)
        matrices = {
            "sin_papagei": (Xtr, Xte),
            "con_papagei": (np.hstack([Xtr, Ztr]), np.hstack([Xte, Zte])),
        }
        for v, (a, _) in matrices.items():
            n_cols[v] = a.shape[1]
            indices[v].append((tr, te))

        for tarea, umbral in TAREAS.items():
            y_tr, y_te = etiquetas[tarea][tr], etiquetas[tarea][te]
            if len(np.unique(y_tr)) < 2:
                continue
            configs = modelos_clasificacion(semilla + i)
            for nombre, config in configs.items():
                for v, (A_tr, A_te) in matrices.items():
                    modelo = clone(config)
                    try:
                        modelo.fit(A_tr, y_tr, sample_weight=w)
                    except TypeError:
                        modelo.fit(A_tr, y_tr)
                    pred = modelo.predict(A_te)
                    proba = modelo.predict_proba(A_te)
                    clases = np.asarray(modelo.classes_)
                    p1 = proba[:, int(np.flatnonzero(clases == 1)[0])]
                    fila = {
                        "pliegue": i + 1,
                        "tarea": tarea,
                        "modelo": nombre,
                        "variante": v,
                        "n_columnas": A_tr.shape[1],
                    }
                    fila.update(_metricas_clf(tarea, y_te, pred, proba, clases))
                    fila["auc_paciente"] = _auc_paciente(sujetos[te], y[te], p1, umbral)
                    filas.append(fila)
                    oof.append(
                        pd.DataFrame(
                            {
                                "subject_id": sujetos[te],
                                "win_index": win[te],
                                "pliegue": i + 1,
                                "tarea": tarea,
                                "modelo": nombre,
                                "variante": v,
                                "y_true": y[te],
                                "y_pred": p1,
                            }
                        )
                    )
                    if (
                        tarea == "binaria"
                        and nombre == MODELO_DECISION
                        and len(np.unique(y_te)) == 2
                    ):
                        fpr, tpr, _ = roc_curve(y_te, p1)
                        roc[v].append(np.interp(REJILLA_FPR, fpr, tpr))
        print(f"[cv10_papagei] pliegue {i + 1}/{len(pliegues)} listo", flush=True)

    clf = pd.DataFrame(filas)
    oof_df = pd.concat(oof, ignore_index=True)
    resumen = resumir(clf, oof_df, semilla)
    resumen.update(
        {
            "n_pliegues": len(pliegues),
            "semilla": semilla,
            "n_pacientes": int(len(set(sujetos))),
            "n_ventanas": int(len(base)),
            "n_columnas": n_cols,
            "n_componentes_pca": N_COMPONENTES,
            "limitacion": LIMITACION,
        }
    )
    return {"clasificacion": clf, "oof": oof_df, "roc": roc, "indices": indices,
            "resumen": resumen}


def _ic_t(d: np.ndarray) -> tuple[float, float]:
    from scipy import stats

    n = d.size
    if n < 2:
        return float("nan"), float("nan")
    m, de = float(d.mean()), float(d.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1)) * de / np.sqrt(n)
    return m - h, m + h


def resumir(clf: pd.DataFrame, oof: pd.DataFrame, semilla: int) -> dict[str, Any]:
    medias = []
    for (tarea, modelo, v), g in clf.groupby(["tarea", "modelo", "variante"]):
        fila: dict[str, Any] = {"tarea": tarea, "modelo": modelo, "variante": v,
                                "n_pliegues": len(g)}
        for m in METRICAS:
            x = g[m].dropna().to_numpy(float)
            fila[f"{m}_media"] = float(x.mean()) if x.size else None
            fila[f"{m}_de"] = float(x.std(ddof=1)) if x.size > 1 else None
        medias.append(fila)

    diferencias = []
    for (tarea, modelo), g in clf.groupby(["tarea", "modelo"]):
        fila = {"tarea": tarea, "modelo": modelo}
        for m in METRICAS:
            piv = g.pivot(index="pliegue", columns="variante", values=m).dropna()
            if not set(VARIANTES) <= set(piv.columns):
                continue
            d = (piv["con_papagei"] - piv["sin_papagei"]).to_numpy(float)
            lo, hi = _ic_t(d)
            fila[m] = {
                "media": float(d.mean()) if d.size else None,
                "de": float(d.std(ddof=1)) if d.size > 1 else None,
                "n_pliegues": int(d.size),
                "n_positivos": int((d > 0).sum()),
                "ic95_t": [lo, hi],
            }
        diferencias.append(fila)

    oof_b = oof[oof["tarea"] == "binaria"].assign(
        escalon=lambda d: d["modelo"] + "|" + d["variante"]
    )
    ic_auc = {
        m: ic_delta_auc_paciente(oof_b, f"{m}|con_papagei", f"{m}|sin_papagei", semilla=semilla)
        for m in MODELOS_IC_AUC
        if (oof_b["modelo"] == m).any()
    }

    def _dif(tarea: str, modelo: str, metrica: str) -> float | None:
        for f in diferencias:
            if f["tarea"] == tarea and f["modelo"] == modelo and metrica in f:
                return f[metrica]["media"]
        return None

    def _media(tarea: str, modelo: str, v: str, metrica: str) -> float | None:
        for f in medias:
            if (f["tarea"], f["modelo"], f["variante"]) == (tarea, modelo, v):
                return f[f"{metrica}_media"]
        return None

    ic_lgbm = ic_auc.get(MODELO_DECISION, {})
    d_auc = _dif("binaria", MODELO_DECISION, "auc")
    auc_con = _media("binaria", MODELO_DECISION, "con_papagei", "auc")
    return {
        "medias": medias,
        "diferencias_pareadas": diferencias,
        "ic_delta_auc_paciente_binaria": ic_auc,
        "papagei_mejora_clasificacion": bool(
            ic_lgbm.get("ic_inf", float("nan")) > 0 and d_auc is not None and d_auc > 0
        ),
        "alcanza_auc_0_70": bool(auc_con is not None and auc_con >= 0.70),
        "criterios": {
            "papagei_mejora_clasificacion": "ic_inf ΔAUC paciente LightGBM-clf binaria > 0 "
            "y media de ΔAUC ventana por pliegue > 0",
            "alcanza_auc_0_70": "AUC ventana medio de LightGBM-clf binaria con_papagei >= 0.70",
        },
    }


def figura_roc(roc: dict[str, list[np.ndarray]], ruta: Path) -> Path | None:
    if not any(roc.values()):
        return None
    from src.modeling.validacion_cruzada import _plt

    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for v in VARIANTES:
        if not roc[v]:
            continue
        c = np.vstack(roc[v])
        c[:, 0] = 0.0
        media = c.mean(axis=0)
        auc = float(np.trapezoid(media, REJILLA_FPR))
        ax.plot(REJILLA_FPR, media, label=f"{v.replace('_', ' ')} (AUC media {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Azar (AUC 0.50)")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("LightGBM-clf · PAS ≥ 140 · CV10 por paciente")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ruta


def _f(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}"


def resumen_md(r: dict[str, Any]) -> str:
    lineas = [
        "# CV10 de clasificación con y sin PaPaGei-S",
        "",
        f"{r['n_pacientes']} pacientes · {r['n_ventanas']} ventanas de desarrollo · "
        f"{r['n_pliegues']} pliegues por paciente (los de ejecutar_cv) · columnas "
        f"sin / con PaPaGei: {r['n_columnas'].get('sin_papagei')} / "
        f"{r['n_columnas'].get('con_papagei')}.",
        "",
        "## Media ± DE entre pliegues",
        "",
        "| Tarea | Modelo | Variante | AUC | AUC paciente | Precisión | Sensibilidad | F1 | "
        "Exact. bal. |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f in r["medias"]:
        celdas = [f"{_f(f[f'{m}_media'])} ± {_f(f[f'{m}_de'])}" for m in METRICAS]
        lineas.append(f"| {f['tarea']} | {f['modelo']} | {f['variante']} | "
                      + " | ".join(celdas) + " |")
    lineas += [
        "",
        "## Diferencias pareadas por pliegue (con − sin PaPaGei): media [IC 95 % t] (pliegues > 0)",
        "",
        "| Tarea | Modelo | " + " | ".join(METRICAS) + " |",
        "|---|---|" + "---|" * len(METRICAS),
    ]
    for f in r["diferencias_pareadas"]:
        celdas = []
        for m in METRICAS:
            d = f.get(m)
            celdas.append(
                f"{_f(d['media'])} [{_f(d['ic95_t'][0])}; {_f(d['ic95_t'][1])}] "
                f"({d['n_positivos']}/{d['n_pliegues']})" if d else "-"
            )
        lineas.append(f"| {f['tarea']} | {f['modelo']} | " + " | ".join(celdas) + " |")
    lineas += ["", "## ΔAUC paciente (binaria, OOF agrupadas, bootstrap por paciente)", ""]
    for m, ic in r["ic_delta_auc_paciente_binaria"].items():
        lineas.append(f"* {m}: {_f(ic['diferencia'])} [{_f(ic['ic_inf'])}; {_f(ic['ic_sup'])}]")
    lineas += [
        "",
        f"**papagei_mejora_clasificacion = {r['papagei_mejora_clasificacion']}** "
        f"({r['criterios']['papagei_mejora_clasificacion']}).",
        "",
        f"**alcanza_auc_0_70 = {r['alcanza_auc_0_70']}** ({r['criterios']['alcanza_auc_0_70']}).",
        "",
        f"Limitación: {r['limitacion']}.",
    ]
    return "\n".join(lineas) + "\n"


def guardar(res: dict[str, Any], out: Path = OUT_DIR) -> None:
    out.mkdir(parents=True, exist_ok=True)
    res["clasificacion"].to_csv(out / "cv_clasificacion.csv", index=False)
    res["oof"].to_csv(out / "oof_probabilidades.csv", index=False)
    (out / "resumen.json").write_text(
        json.dumps(res["resumen"], indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    (out / "resumen.md").write_text(resumen_md(res["resumen"]), encoding="utf-8")
    figura_roc(res["roc"], out / "roc_lightgbm_con_sin_papagei.png")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CV10 de clasificación con y sin PaPaGei-S.")
    p.add_argument("--pliegues", type=int, default=10)
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    args = p.parse_args(argv)

    from src.modeling.abt import cargar_abt

    abt = cargar_abt(ConfigFase3().abt_dir)
    res = evaluar(abt, cargar_embeddings(), n_pliegues=args.pliegues, semilla=args.semilla)
    guardar(res, OUT_DIR)
    print(resumen_md(res["resumen"]))
    print(f"[cv10_papagei] salidas en {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
