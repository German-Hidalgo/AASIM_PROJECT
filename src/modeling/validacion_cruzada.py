from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import (
    CLASES_SBP_BORDES,
    CLASES_SBP_NOMBRES,
    SEMILLA_DEFAULT,
    ConfigFase3,
)
from src.modeling.validation import metricas_regresion

UMBRAL_HIPERTENSION: float = 140.0
UMBRAL_HIPERTENSION_130: float = 130.0
REJILLA_FPR: np.ndarray = np.linspace(0.0, 1.0, 101)


def pliegues_por_paciente(
    sujetos: np.ndarray,
    estrato_por_sujeto: dict[str, int],
    n_pliegues: int,
    semilla: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    sujetos = np.asarray(sujetos, dtype=str)
    unicos = np.array(sorted(set(sujetos)))
    k = min(n_pliegues, len(unicos))
    if k < n_pliegues:
        print(
            f"[cv] AVISO: {len(unicos)} pacientes < {n_pliegues} pliegues; "
            f"se usan {k} pliegues (uno por paciente).",
            flush=True,
        )
    if k < 2:
        raise ValueError("Se necesitan al menos 2 pacientes para la CV.")
    rng = np.random.default_rng(semilla)
    grupo_de: dict[str, int] = {}
    for estrato in sorted(set(estrato_por_sujeto.values())):
        del_estrato = [s for s in unicos if estrato_por_sujeto[s] == estrato]
        rng.shuffle(del_estrato)
        desfase = int(rng.integers(0, k))
        for i, s in enumerate(del_estrato):
            grupo_de[s] = (i + desfase) % k
    pliegues: list[tuple[np.ndarray, np.ndarray]] = []
    grupos_fila = np.array([grupo_de[s] for s in sujetos])
    for g in range(k):
        te = np.flatnonzero(grupos_fila == g)
        tr = np.flatnonzero(grupos_fila != g)
        pliegues.append((tr, te))
    return pliegues


def columnas_cv(df: pd.DataFrame) -> list[str]:
    from src.modeling.escalera_modelos import PAT_EXCLUIDAS_SIN_CALIBRAR

    return sorted(
        c for c in df.columns
        if c.startswith("feat_") and c not in PAT_EXCLUIDAS_SIN_CALIBRAR
    )


def pesos_por_paciente(sujetos: np.ndarray) -> np.ndarray:
    sujetos = np.asarray(sujetos, dtype=str)
    conteo = pd.Series(sujetos).value_counts()
    w = np.array([1.0 / conteo[s] for s in sujetos], dtype=float)
    return w * len(w) / w.sum()


def mae_por_paciente(y: np.ndarray, pred: np.ndarray, sujetos: np.ndarray) -> float:
    df = pd.DataFrame({"s": np.asarray(sujetos, dtype=str), "e": np.abs(pred - y)})
    return float(df.groupby("s")["e"].mean().mean())


def modelos_regresion(semilla: int) -> dict[str, Any]:
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import Ridge

    modelos: dict[str, Any] = {
        "Dummy-media": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(alpha=10.0),
    }
    try:
        from lightgbm import LGBMRegressor

        modelos["LightGBM"] = LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=50,
            feature_fraction=0.6,
            bagging_fraction=0.7,
            bagging_freq=1,
            reg_lambda=1.0,
            random_state=semilla,
            n_jobs=-1,
            verbosity=-1,
        )
    except ImportError:
        pass
    return modelos


def modelos_clasificacion(semilla: int) -> dict[str, Any]:
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    modelos: dict[str, Any] = {
        "Dummy-mayoritaria": DummyClassifier(strategy="prior"),
        "RegresionLogistica": LogisticRegression(
            max_iter=4000, class_weight="balanced", C=0.5
        ),
    }
    try:
        from lightgbm import LGBMClassifier

        modelos["LightGBM-clf"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=50,
            feature_fraction=0.6,
            bagging_fraction=0.7,
            bagging_freq=1,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=semilla,
            n_jobs=-1,
            verbosity=-1,
        )
    except ImportError:
        pass
    return modelos


def etiquetas_clasificacion(y_sbp: np.ndarray) -> dict[str, np.ndarray]:
    y = np.asarray(y_sbp, dtype=float)
    tres = pd.cut(
        pd.Series(np.clip(y, CLASES_SBP_BORDES[0], CLASES_SBP_BORDES[-1] - 1e-6)),
        bins=CLASES_SBP_BORDES,
        labels=CLASES_SBP_NOMBRES,
        right=False,
    ).astype(str)
    return {
        "binaria": (y >= UMBRAL_HIPERTENSION).astype(int),
        "binaria_130": (y >= UMBRAL_HIPERTENSION_130).astype(int),
        "tres_clases": tres.to_numpy(),
    }


def _metricas_clf(
    tarea: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None,
    clases_modelo: np.ndarray,
) -> dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    binaria = tarea.startswith("binaria")
    prom = "binary" if binaria else "macro"
    etiquetas = [0, 1] if binaria else list(CLASES_SBP_NOMBRES)
    out = {
        "exactitud": float(accuracy_score(y_true, y_pred)),
        "exactitud_balanceada": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(
                y_true, y_pred, average=prom, labels=etiquetas, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, average=prom, labels=etiquetas, zero_division=0
            )
        ),
        "f1": float(
            f1_score(y_true, y_pred, average=prom, labels=etiquetas, zero_division=0)
        ),
        "auc": float("nan"),
    }
    presentes = np.unique(y_true)
    if proba is not None and len(presentes) >= 2:
        try:
            if binaria:
                col = int(np.flatnonzero(clases_modelo == 1)[0])
                out["auc"] = float(roc_auc_score(y_true, proba[:, col]))
            else:
                out["auc"] = float(
                    roc_auc_score(
                        y_true,
                        proba,
                        multi_class="ovr",
                        average="macro",
                        labels=list(clases_modelo),
                    )
                )
        except ValueError:
            pass
    return out


def ejecutar_puerta_control_d3(
    abt: pd.DataFrame,
    n_pliegues: int = 5,
    semilla: int = SEMILLA_DEFAULT,
    target: str = "sbp_mmhg",
) -> dict[str, Any]:
    from src.modeling.pipeline import ajustar, construir_pipeline, transformar

    base = abt[abt["split"].isin(["train", "val"])].reset_index(drop=True)
    if base.empty:
        raise ValueError("La ABT no tiene ventanas en train/val.")
    from src.modeling.escalera_modelos import PAT_EXCLUIDAS_SIN_CALIBRAR, ic_bootstrap_mejora

    cols = columnas_cv(base)
    sujetos = base["subject_id"].astype(str).to_numpy()
    y_reg_real = base[target].to_numpy(dtype=float)

    rng = np.random.RandomState(semilla)
    pacs_unicos = np.array(sorted(set(sujetos)))
    pacs_permutados = rng.permutation(pacs_unicos)
    mapa_permutado = dict(zip(pacs_unicos, pacs_permutados, strict=True))

    s_ser = pd.Series(sujetos)
    medias = pd.Series(y_reg_real).groupby(s_ser).mean()
    media_propia = s_ser.map(medias).to_numpy(float)
    media_ajena = s_ser.map(lambda s: medias[mapa_permutado[s]]).to_numpy(float)
    y_reg_barajado = y_reg_real - media_propia + media_ajena

    estrato = {
        s: int(np.median(y_reg_real[sujetos == s]) >= UMBRAL_HIPERTENSION)
        for s in set(sujetos)
    }
    pliegues = pliegues_por_paciente(sujetos, estrato, n_pliegues, semilla)

    maes_real: list[float] = []
    maes_barajado: list[float] = []

    filas_oof: list[pd.DataFrame] = []
    for i, (tr, te) in enumerate(pliegues):
        pipe = ajustar(construir_pipeline(tuple(cols)), base.loc[tr, cols])
        Xtr = transformar(pipe, base.loc[tr, cols]).to_numpy(dtype=float)
        Xte = transformar(pipe, base.loc[te, cols]).to_numpy(dtype=float)
        w = pesos_por_paciente(sujetos[tr])

        from sklearn.linear_model import Ridge

        m_real = Ridge(alpha=10.0, random_state=semilla + i)
        m_real.fit(Xtr, y_reg_real[tr], sample_weight=w)
        pred_real = m_real.predict(Xte)
        maes_real.append(mae_por_paciente(y_reg_real[te], pred_real, sujetos[te]))

        m_barajado = Ridge(alpha=10.0, random_state=semilla + i)
        m_barajado.fit(Xtr, y_reg_barajado[tr], sample_weight=w)
        pred_barajado = m_barajado.predict(Xte)
        maes_barajado.append(mae_por_paciente(y_reg_barajado[te], pred_barajado, sujetos[te]))
        filas_oof.append(pd.DataFrame({
            "subject_id": sujetos[te], "escalon": "real",
            "y_true": y_reg_real[te], "y_pred": pred_real,
        }))
        filas_oof.append(pd.DataFrame({
            "subject_id": sujetos[te], "escalon": "barajado",
            "y_true": y_reg_barajado[te], "y_pred": pred_barajado,
        }))

    mae_r = float(np.mean(maes_real))
    mae_b = float(np.mean(maes_barajado))
    mejora = float(100.0 * (mae_b - mae_r) / mae_b) if mae_b > 0 else 0.0
    oof = pd.concat(filas_oof, ignore_index=True)
    ic = ic_bootstrap_mejora(oof, "real", referencia="barajado", semilla=semilla)
    supera = bool(ic["ic_inf"] > 0.0)

    return {
        "mae_real_paciente": round(mae_r, 4),
        "mae_barajado_paciente": round(mae_b, 4),
        "mejora_vs_barajado_pct": round(mejora, 2),
        "ic_bootstrap_mejora_mmhg": ic,
        "criterio": (
            "v2: IC 95 % bootstrap por paciente de MAE_barajado - MAE_real con límite "
            "inferior > 0 (sustituye a mejora >= 15 %)"
        ),
        "columnas_excluidas": list(PAT_EXCLUIDAS_SIN_CALIBRAR),
        "supera_puerta": supera,
        "veredicto": "CON_SENAL" if supera else "SIN_SENAL_REVISAR_DATOS",
    }


def ejecutar_cv(
    abt: pd.DataFrame,
    n_pliegues: int = 10,
    semilla: int = SEMILLA_DEFAULT,
    target: str = "sbp_mmhg",
) -> dict[str, Any]:
    from src.modeling.pipeline import ajustar, construir_pipeline, transformar

    base = abt[abt["split"].isin(["train", "val"])].reset_index(drop=True)
    if base.empty:
        raise ValueError("La ABT no tiene ventanas en train/val.")
    from src.modeling.escalera_modelos import PAT_EXCLUIDAS_SIN_CALIBRAR

    cols = columnas_cv(base)
    sujetos = base["subject_id"].astype(str).to_numpy()
    y_reg = base[target].to_numpy(dtype=float)
    tareas = etiquetas_clasificacion(y_reg)

    estrato = {
        s: int(np.median(y_reg[sujetos == s]) >= UMBRAL_HIPERTENSION)
        for s in set(sujetos)
    }
    pliegues = pliegues_por_paciente(sujetos, estrato, n_pliegues, semilla)
    print(
        f"[cv] {len(pliegues)} pliegues · {len(set(sujetos))} pacientes · "
        f"{len(base)} ventanas · {len(cols)} características · "
        f"{sum(estrato.values())} pacientes hipertensos (mediana)",
        flush=True,
    )

    filas_reg: list[dict[str, Any]] = []
    filas_clf: list[dict[str, Any]] = []
    roc_binaria: dict[str, list[np.ndarray]] = {}
    from sklearn.metrics import roc_curve

    for i, (tr, te) in enumerate(pliegues):
        pipe = ajustar(construir_pipeline(tuple(cols)), base.loc[tr, cols])
        Xtr = transformar(pipe, base.loc[tr, cols]).to_numpy(dtype=float)
        Xte = transformar(pipe, base.loc[te, cols]).to_numpy(dtype=float)
        w = pesos_por_paciente(sujetos[tr])
        n_pac_te = len(set(sujetos[te]))

        for nombre, modelo in modelos_regresion(semilla + i).items():
            try:
                modelo.fit(Xtr, y_reg[tr], sample_weight=w)
            except TypeError:
                modelo.fit(Xtr, y_reg[tr])
            pred = np.asarray(modelo.predict(Xte), dtype=float)
            m = metricas_regresion(y_reg[te], pred)
            filas_reg.append(
                {
                    "pliegue": i + 1,
                    "modelo": nombre,
                    "n_pacientes_eval": n_pac_te,
                    "n_ventanas_eval": len(te),
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "r_pearson": m["r_pearson"],
                    "mae_por_paciente": mae_por_paciente(y_reg[te], pred, sujetos[te]),
                }
            )

        for tarea, y_todas in tareas.items():
            y_tr, y_te = y_todas[tr], y_todas[te]
            if len(np.unique(y_tr)) < 2:
                continue
            for nombre, modelo in modelos_clasificacion(semilla + i).items():
                try:
                    modelo.fit(Xtr, y_tr, sample_weight=w)
                except TypeError:
                    modelo.fit(Xtr, y_tr)
                pred = modelo.predict(Xte)
                proba = (
                    modelo.predict_proba(Xte)
                    if hasattr(modelo, "predict_proba")
                    else None
                )
                fila = {
                    "pliegue": i + 1,
                    "tarea": tarea,
                    "modelo": nombre,
                    "n_pacientes_eval": n_pac_te,
                    "n_ventanas_eval": len(te),
                }
                fila.update(
                    _metricas_clf(tarea, y_te, pred, proba, np.asarray(modelo.classes_))
                )
                filas_clf.append(fila)
                if (
                    tarea.startswith("binaria")
                    and proba is not None
                    and len(np.unique(y_te)) == 2
                ):
                    col = int(np.flatnonzero(np.asarray(modelo.classes_) == 1)[0])
                    fpr, tpr, _ = roc_curve(y_te, proba[:, col])
                    clave_roc = nombre if tarea == "binaria" else f"{nombre} [{tarea}]"
                    roc_binaria.setdefault(clave_roc, []).append(
                        np.interp(REJILLA_FPR, fpr, tpr)
                    )
        print(f"[cv] pliegue {i + 1}/{len(pliegues)} listo", flush=True)

    reg = pd.DataFrame(filas_reg)
    clf = pd.DataFrame(filas_clf)
    resumen = {
        "n_pliegues": len(pliegues),
        "n_pacientes": len(set(sujetos)),
        "n_ventanas": len(base),
        "semilla": semilla,
        "umbral_hipertension_mmhg": UMBRAL_HIPERTENSION,
        "umbral_hipertension_130_mmhg": UMBRAL_HIPERTENSION_130,
        "excluidas_sin_calibrar": list(PAT_EXCLUIDAS_SIN_CALIBRAR),
        "n_caracteristicas": len(cols),
        "regresion": _resumir(
            reg, ["mae", "rmse", "r_pearson", "mae_por_paciente"], ["modelo"]
        ),
        "clasificacion": _resumir(
            clf,
            ["auc", "precision", "recall", "f1", "exactitud", "exactitud_balanceada"],
            ["tarea", "modelo"],
        ),
    }
    return {
        "regresion": reg,
        "clasificacion": clf,
        "roc_binaria": roc_binaria,
        "resumen": resumen,
    }


def _resumir(
    df: pd.DataFrame, metricas: list[str], por: list[str]
) -> list[dict[str, Any]]:
    if df.empty:
        return []
    out = []
    for claves, g in df.groupby(por):
        claves = claves if isinstance(claves, tuple) else (claves,)
        fila: dict[str, Any] = dict(zip(por, [str(c) for c in claves], strict=True))
        fila["n_pliegues"] = len(g)
        for m in metricas:
            valores = g[m].dropna().to_numpy(dtype=float)
            fila[f"{m}_media"] = (
                round(float(valores.mean()), 4) if valores.size else None
            )
            fila[f"{m}_de"] = (
                round(float(valores.std(ddof=1)), 4) if valores.size > 1 else None
            )
            if m == "auc":
                fila["auc_pliegues_validos"] = int(valores.size)
        out.append(fila)
    return out


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figura_roc_media(roc: dict[str, list[np.ndarray]], ruta: Path) -> Path | None:
    if not roc:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for nombre, curvas in sorted(roc.items()):
        c = np.vstack(curvas)
        c[:, 0] = 0.0
        media, de = (
            c.mean(axis=0),
            c.std(axis=0, ddof=1) if len(curvas) > 1 else np.zeros(c.shape[1]),
        )
        auc_media = float(np.trapezoid(media, REJILLA_FPR))
        (linea,) = ax.plot(
            REJILLA_FPR,
            media,
            label=f"{nombre} (AUC media {auc_media:.2f}, {len(curvas)} pliegues)",
        )
        ax.fill_between(
            REJILLA_FPR,
            np.clip(media - de, 0, 1),
            np.clip(media + de, 0, 1),
            alpha=0.15,
            color=linea.get_color(),
        )
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Azar (AUC 0.50)")
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos (recall)")
    ax.set_title("ROC media de la CV por paciente · hipertensa (PAS ≥ 140) vs no")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ruta


def figura_boxplot_clf(clf: pd.DataFrame, tarea: str, ruta: Path) -> Path | None:
    datos = clf[clf["tarea"] == tarea]
    if datos.empty:
        return None
    plt = _plt()
    metricas = ["auc", "precision", "recall", "f1", "exactitud_balanceada"]
    modelos = sorted(datos["modelo"].unique())
    fig, axes = plt.subplots(
        1, len(metricas), figsize=(3.1 * len(metricas), 4.2), sharey=True
    )
    for ax, m in zip(axes, metricas, strict=True):
        series = [datos.loc[datos["modelo"] == mod, m].dropna() for mod in modelos]
        ax.boxplot(series, tick_labels=[m_.replace("-", "\n") for m_ in modelos])
        ax.set_title(m.replace("_", " "))
        ax.tick_params(axis="x", labelsize=7)
        nivel_azar = 0.5 if tarea.startswith("binaria") else 1 / 3
        if m in ("auc", "exactitud_balanceada", "recall"):
            ax.axhline(nivel_azar, ls="--", color="gray", lw=1)
    axes[0].set_ylim(-0.02, 1.02)
    fig.suptitle(
        f"CV por paciente · tarea {tarea.replace('_', ' ')} (línea gris: nivel de azar)"
    )
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ruta


def figura_mae_pliegues(reg: pd.DataFrame, ruta: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for nombre, g in reg.groupby("modelo"):
        g = g.sort_values("pliegue")
        ax.plot(g["pliegue"], g["mae_por_paciente"], "o-", label=str(nombre))
    ax.set_xlabel("Pliegue")
    ax.set_ylabel("MAE de PAS por paciente (mmHg)")
    ax.set_title("Error por pliegue de la validación cruzada")
    ax.set_xticks(sorted(reg["pliegue"].unique()))
    ax.legend(fontsize=8)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ruta


def guardar_salidas(res: dict[str, Any], out_dir: Path, figura_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    res["regresion"].to_csv(out_dir / "cv_regresion.csv", index=False)
    res["clasificacion"].to_csv(out_dir / "cv_clasificacion.csv", index=False)
    (out_dir / "cv_resumen.json").write_text(
        json.dumps(res["resumen"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    figura_roc_media(res["roc_binaria"], figura_dir / "cv_roc_media_binaria.png")
    figura_boxplot_clf(
        res["clasificacion"], "binaria", figura_dir / "cv_boxplot_binaria.png"
    )
    figura_boxplot_clf(
        res["clasificacion"], "tres_clases", figura_dir / "cv_boxplot_tres_clases.png"
    )
    if not res["regresion"].empty:
        figura_mae_pliegues(res["regresion"], figura_dir / "cv_mae_por_pliegue.png")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="FASE 3 - Bloque 10: CV de 10 pliegues por paciente"
    )
    p.add_argument("--abt-dir", type=Path, default=None)
    p.add_argument("--pliegues", type=int, default=10)
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument(
        "--puerta-d3",
        action="store_true",
        help="ejecuta la prueba de control D3 (PAS barajada entre pacientes)",
    )
    args = p.parse_args(argv)
    from src.modeling.abt import cargar_abt

    cfg = ConfigFase3(
        semilla=args.semilla, abt_dir=args.abt_dir or ConfigFase3().abt_dir
    )
    df_abt = cargar_abt(cfg.abt_dir)
    if args.puerta_d3:
        d3 = ejecutar_puerta_control_d3(df_abt, semilla=args.semilla)
        print(json.dumps(d3, indent=2, ensure_ascii=False))
        return 0 if d3["supera_puerta"] else 1

    res = ejecutar_cv(
        df_abt, n_pliegues=args.pliegues, semilla=args.semilla
    )
    out = cfg.out_base / "cv10"
    guardar_salidas(res, out, cfg.figura_dir)
    print(json.dumps(res["resumen"]["clasificacion"], indent=2, ensure_ascii=False))
    print(f"[cv] salidas en {out} y {cfg.figura_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
