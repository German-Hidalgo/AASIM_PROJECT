from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.modeling.config import SEMILLA_DEFAULT
from src.modeling.modo_calibrado import (
    _ajustar_predecir,
    columnas_delta,
    preparar_datos_calibrados,
)

RAIZ = Path(__file__).resolve().parents[2]
UMBRAL_HTA = 140.0
META_AUC = 0.80
ESTANDAR_AAMI_MAE = 8.0
MODELO_DEFAULT = "lightgbm"
NOMBRE_MODELO: dict[str, str] = {"lightgbm": "LightGBM", "ridge": "Ridge"}
K_CALIBRACION = 3
DIST_MIN_MUESTRAS = 10


def _auc_seguro(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def _ap_seguro(y: np.ndarray, s: np.ndarray) -> float:
    return (
        float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else float("nan")
    )


def _metricas_binarias(y_true: np.ndarray, puntaje: np.ndarray) -> dict[str, float]:
    y_pred = (puntaje >= UMBRAL_HTA).astype(int)
    return {
        "auc": _auc_seguro(y_true, puntaje),
        "ap": _ap_seguro(y_true, puntaje),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "prec": float(precision_score(y_true, y_pred, zero_division=0)),
        "rec": float(recall_score(y_true, y_pred, zero_division=0)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
    }


def evaluar(
    abt: pd.DataFrame,
    split: str = "val",
    k_calibracion: int = K_CALIBRACION,
    tipo_modelo: str = MODELO_DEFAULT,
    semilla: int = SEMILLA_DEFAULT,
) -> dict[str, Any]:
    _, ev = preparar_datos_calibrados(abt, k_calibracion=k_calibracion)
    tr = ev[ev["split"] == "train"].reset_index(drop=True)
    va = ev[ev["split"] == split].reset_index(drop=True)
    if tr.empty or va.empty:
        raise ValueError(
            f"No hay ventanas de train o de '{split}' tras calibrar (k={k_calibracion})."
        )

    if tipo_modelo not in NOMBRE_MODELO:
        raise ValueError(f"tipo_modelo debe ser uno de {list(NOMBRE_MODELO)}")
    delta_cols = columnas_delta(ev, True)

    base = va["target_base"].to_numpy(dtype=float)
    sbp_real = va["target_real"].to_numpy(dtype=float)
    sbp_pred = base + _ajustar_predecir(tipo_modelo, tr, va, delta_cols, semilla)

    y_v = (sbp_real >= UMBRAL_HTA).astype(int)

    df_pac = pd.DataFrame(
        {
            "subject_id": va["subject_id"].to_numpy(),
            "y_true": y_v,
            "sbp_pred": sbp_pred,
            "sbp_base": base,
            "sbp_real": sbp_real,
        }
    )
    pac = df_pac.groupby("subject_id").mean()
    y_p = (pac["y_true"] >= 0.5).astype(int).to_numpy()

    err = sbp_pred - sbp_real
    err_base = base - sbp_real
    resultado: dict[str, Any] = {
        "split": split,
        "k_calibracion": k_calibracion,
        "tipo_modelo": tipo_modelo,
        "nombre_modelo": NOMBRE_MODELO[tipo_modelo],
        "semilla": semilla,
        "n_columnas_delta": len(delta_cols),
        "umbral_hta_mmhg": UMBRAL_HTA,
        "n_ventanas": len(va),
        "n_pacientes": int(va["subject_id"].nunique()),
        "n_ventanas_train": len(tr),
        "n_pacientes_train": int(tr["subject_id"].nunique()),
        "prevalencia_hta_paciente": float(y_p.mean()),
        "prevalencia_hta_ventana": float(y_v.mean()),
        "modelo": {
            "ventana": _metricas_binarias(y_v, sbp_pred),
            "paciente": _metricas_binarias(y_p, pac["sbp_pred"].to_numpy()),
        },
        "solo_calibracion": {
            "ventana": _metricas_binarias(y_v, base),
            "paciente": _metricas_binarias(y_p, pac["sbp_base"].to_numpy()),
        },
        "regresion": {
            "mae_modelo": float(np.mean(np.abs(err))),
            "mae_solo_calibracion": float(np.mean(np.abs(err_base))),
            "sesgo_modelo": float(np.mean(err)),
            "sd_error_modelo": float(np.std(err, ddof=1)),
            "r_modelo": float(np.corrcoef(sbp_real, sbp_pred)[0, 1]),
        },
        "meta_auc": META_AUC,
    }
    auc_p = resultado["modelo"]["paciente"]["auc"]
    resultado["meta_auc_superada"] = bool(np.isfinite(auc_p) and auc_p >= META_AUC)

    va = va.assign(error_abs=np.abs(err), error_abs_base=np.abs(err_base))
    resultado["_datos"] = {
        "y_v": y_v,
        "y_p": y_p,
        "sbp_pred": sbp_pred,
        "sbp_real": sbp_real,
        "base": base,
        "pac_pred": pac["sbp_pred"].to_numpy(),
        "pac_base": pac["sbp_base"].to_numpy(),
        "va": va,
    }
    return resultado


NOMBRES = [
    ("auc", "AUC (Área bajo ROC)"),
    ("f1", "F1-Score"),
    ("prec", "Precisión (VPP)"),
    ("rec", "Recall (Sensibilidad)"),
    ("acc", "Exactitud"),
    ("bal_acc", "Exactitud Balanceada"),
]


def imprimir(res: dict[str, Any]) -> None:
    m, b = res["modelo"], res["solo_calibracion"]
    ancho = 84
    print("\n" + "=" * ancho)
    print("      EVALUACIÓN AASIM: MODO CALIBRADO (Delta-PAS)")
    print("=" * ancho)
    print(
        f"Conjunto: {res['split'].upper()} · {res['n_pacientes']} pacientes · "
        f"{res['n_ventanas']} ventanas · calibración k={res['k_calibracion']} · "
        f"modelo {res['nombre_modelo']}"
    )
    print("-" * ancho)
    print(
        f"{'Métrica':<25} | {'Por Ventana':<12} | {'Por Paciente':<12} | {'Solo calib. (pac.)':<18}"
    )
    print("-" * ancho)
    for k, nombre in NOMBRES:
        print(
            f"{nombre:<25} | {m['ventana'][k]:<12.4f} | {m['paciente'][k]:<12.4f} | "
            f"{b['paciente'][k]:<18.4f}"
        )
    print("-" * ancho)
    r = res["regresion"]
    print(
        f"MAE PAS modelo = {r['mae_modelo']:.2f} mmHg · solo calibración = "
        f"{r['mae_solo_calibracion']:.2f} mmHg · r = {r['r_modelo']:.3f}"
    )
    auc_p = m["paciente"]["auc"]
    print(
        f"Meta de AUC >= {META_AUC:.2f} superada: {res['meta_auc_superada']} (AUC Paciente = {auc_p:.4f})"
    )
    print(
        f"Aporte del {res['nombre_modelo']} sobre solo calibración (AUC paciente): "
        f"{auc_p - b['paciente']['auc']:+.4f}"
    )
    print("=" * ancho + "\n")


def guardar_json(res: dict[str, Any], destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    limpio = {k: v for k, v in res.items() if not k.startswith("_")}
    destino.write_text(
        json.dumps(limpio, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[+] Métricas guardadas en: {destino}")


def _configurar_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    estilo = "seaborn-v0_8-whitegrid"
    plt.style.use(estilo if estilo in plt.style.available else "default")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )
    return plt


def _tabla(plt, res: dict[str, Any], out: Path) -> None:
    m, b = res["modelo"], res["solo_calibracion"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axis("off")
    fig.suptitle(
        "SISTEMA AASIM — EVALUACIÓN MODO CALIBRADO (Delta-PAS)\n"
        "Prueba de Concepto SaMD · PulseDB v2.0 (ECG + PPG)",
        fontsize=14,
        fontweight="bold",
        color="#1a365d",
        y=0.97,
    )
    columnas = [
        "Métrica de Desempeño",
        "Por Ventana (10s)",
        "Por Paciente (Medias)",
        "Solo calibración (Pac.)",
    ]
    nombres_tabla = {
        "auc": "AUC (Área bajo Curva ROC)",
        "prec": "Precisión (VPP)",
        "acc": "Exactitud Global",
    }
    filas = [
        [
            nombres_tabla.get(k, nombre),
            f"{m['ventana'][k]:.4f}",
            f"{m['paciente'][k]:.4f}",
            f"{b['paciente'][k]:.4f}",
        ]
        for k, nombre in NOMBRES
    ]
    tabla = ax.table(
        cellText=filas,
        colLabels=columnas,
        loc="center",
        cellLoc="center",
        colWidths=[0.36, 0.2, 0.22, 0.22],
    )
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(11)
    tabla.scale(1.0, 1.9)
    for (r, c), celda in tabla.get_celld().items():
        celda.set_edgecolor("#cbd5e0")
        if r == 0:
            celda.set_facecolor("#2b6cb0")
            celda.set_text_props(color="white", weight="bold")
            continue
        celda.set_facecolor("#f7fafc" if r % 2 == 1 else "#edf2f7")
        if c == 0:
            celda.set_text_props(weight="bold")
        elif c == 2:
            celda.set_text_props(weight="bold", color="#1a365d")
        elif c == 3:
            celda.set_text_props(color="#718096", style="italic")

    auc_p = m["paciente"]["auc"]
    if res["meta_auc_superada"]:
        texto = (
            f"META DE AUC ≥ {META_AUC:.2f} SUPERADA — AUC por paciente = {auc_p:.4f}"
        )
        colores = ("#22543d", "#c6f6d5", "#38a169")
    else:
        texto = f"META DE AUC ≥ {META_AUC:.2f} NO ALCANZADA — AUC por paciente = {auc_p:.4f}"
        colores = ("#742a2a", "#fed7d7", "#e53e3e")
    fig.text(
        0.5,
        0.11,
        texto,
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=colores[0],
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": colores[1],
            "edgecolor": colores[2],
            "lw": 1.5,
        },
    )
    nombre_split = "validación" if res["split"] == "val" else res["split"]
    fig.text(
        0.5,
        0.03,
        f"Cohorte de {nombre_split}: {res['n_pacientes']} pacientes independientes · "
        f"{res['n_ventanas']} ventanas evaluadas · Calibración k={res['k_calibracion']} ventanas",
        ha="center",
        fontsize=9,
        color="#718096",
        style="italic",
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _roc(plt, res: dict[str, Any], out: Path) -> None:
    d, m, b = res["_datos"], res["modelo"], res["solo_calibracion"]
    fig, ax = plt.subplots(figsize=(7, 6))
    if len(np.unique(d["y_p"])) == 2:
        fpr, tpr, _ = roc_curve(d["y_p"], d["pac_pred"])
        ax.plot(
            fpr,
            tpr,
            color="#2b6cb0",
            lw=2.5,
            label=f"Nivel Paciente (AUC = {m['paciente']['auc']:.4f})",
        )
    if len(np.unique(d["y_v"])) == 2:
        fpr, tpr, _ = roc_curve(d["y_v"], d["sbp_pred"])
        ax.plot(
            fpr,
            tpr,
            color="#dd6b20",
            lw=2,
            ls="--",
            label=f"Nivel Ventana (AUC = {m['ventana']['auc']:.4f})",
        )
    if len(np.unique(d["y_p"])) == 2:
        fpr, tpr, _ = roc_curve(d["y_p"], d["pac_base"])
        ax.plot(
            fpr,
            tpr,
            color="#805ad5",
            lw=1.6,
            ls=(0, (5, 2, 1, 2)),
            alpha=0.85,
            label=f"Solo calibración, paciente (AUC = {b['paciente']['auc']:.4f})",
        )
    ax.plot(
        [0, 1], [0, 1], color="#a0aec0", ls=":", lw=1.5, label="Azar (AUC = 0.5000)"
    )
    ax.axhline(
        META_AUC,
        color="#38a169",
        ls="-.",
        alpha=0.5,
        label=f"Umbral meta ({META_AUC:.2f})",
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("1 - Especificidad (Tasa de Falsos Positivos)")
    ax.set_ylabel("Sensibilidad (Tasa de Verdaderos Positivos)")
    ax.set_title(
        f"Curva ROC — Detección de HTA (PAS >= {UMBRAL_HTA:.0f} mmHg)\nModo Calibrado (Delta-PAS)",
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _pr(plt, res: dict[str, Any], out: Path) -> None:
    d, m, b = res["_datos"], res["modelo"], res["solo_calibracion"]
    fig, ax = plt.subplots(figsize=(7, 6))
    if len(np.unique(d["y_p"])) == 2:
        p, r, _ = precision_recall_curve(d["y_p"], d["pac_pred"])
        ax.plot(
            r,
            p,
            color="#2b6cb0",
            lw=2.5,
            label=f"Nivel Paciente (AP = {m['paciente']['ap']:.4f})",
        )
    if len(np.unique(d["y_v"])) == 2:
        p, r, _ = precision_recall_curve(d["y_v"], d["sbp_pred"])
        ax.plot(
            r,
            p,
            color="#dd6b20",
            lw=2,
            ls="--",
            label=f"Nivel Ventana (AP = {m['ventana']['ap']:.4f})",
        )
    if len(np.unique(d["y_p"])) == 2:
        p, r, _ = precision_recall_curve(d["y_p"], d["pac_base"])
        ax.plot(
            r,
            p,
            color="#805ad5",
            lw=1.6,
            ls=(0, (5, 2, 1, 2)),
            alpha=0.85,
            label=f"Solo calibración, paciente (AP = {b['paciente']['ap']:.4f})",
        )
    prev = res["prevalencia_hta_paciente"]
    ax.axhline(
        prev,
        color="#a0aec0",
        ls=":",
        label=f"Prevalencia Pacientes ({prev * 100:.1f}%)",
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall (Sensibilidad)")
    ax.set_ylabel("Precisión (VPP)")
    ax.set_title("Curva Precision-Recall — Modo Calibrado", pad=12)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _bland_altman(plt, res: dict[str, Any], out: Path) -> None:
    d = res["_datos"]
    media = (d["sbp_real"] + d["sbp_pred"]) / 2.0
    dif = d["sbp_pred"] - d["sbp_real"]
    me = float(np.mean(dif))
    sd = float(np.std(dif, ddof=1))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(media, dif, alpha=0.35, color="#3182ce", s=25, edgecolors="none")
    ax.axhline(me, color="#e53e3e", lw=2, label=f"Sesgo medio (ME): {me:+.2f} mmHg")
    ax.axhline(
        me + 1.96 * sd,
        color="#718096",
        lw=1.5,
        ls="--",
        label=f"+1.96 DE ({me + 1.96 * sd:+.2f} mmHg)",
    )
    ax.axhline(
        me - 1.96 * sd,
        color="#718096",
        lw=1.5,
        ls="--",
        label=f"-1.96 DE ({me - 1.96 * sd:+.2f} mmHg)",
    )
    ax.set_xlabel("Media de PAS Real y Predicha (mmHg)")
    ax.set_ylabel("Error: PAS Predicha - PAS Real (mmHg)")
    ax.set_title(
        f"Diagrama de Bland-Altman (N={len(dif)} ventanas)\nAcuerdo Clínico en Modo Calibrado",
        pad=12,
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _dispersion(plt, res: dict[str, Any], out: Path) -> None:
    d = res["_datos"]
    real, pred = d["sbp_real"], d["sbp_pred"]
    lo = float(np.floor(min(real.min(), pred.min()) / 10.0) * 10.0 - 5.0)
    hi = float(np.ceil(max(real.max(), pred.max()) / 10.0) * 10.0 + 5.0)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(real, pred, alpha=0.35, color="#2b6cb0", s=25, edgecolors="none")
    ax.plot(
        [lo, hi], [lo, hi], color="#e53e3e", lw=2, label="Identidad perfecta (y = x)"
    )
    ax.plot([lo, hi], [lo + 10, hi + 10], color="#cbd5e0", ls="--", label="+/- 10 mmHg")
    ax.plot([lo, hi], [lo - 10, hi - 10], color="#cbd5e0", ls="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("PAS Real de Referencia ABP (mmHg)")
    ax.set_ylabel("PAS Predicha Calibrada (mmHg)")
    r = res["regresion"]
    ax.set_title(
        f"PAS Predicha vs Real (r = {r['r_modelo']:.3f}, MAE = {r['mae_modelo']:.2f} mmHg)",
        pad=12,
    )
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _matrices(plt, res: dict[str, Any], out: Path) -> None:
    d = res["_datos"]
    pares = [
        (
            d["y_v"],
            (d["sbp_pred"] >= UMBRAL_HTA).astype(int),
            f"Por Ventana (N={len(d['y_v'])})",
        ),
        (
            d["y_p"],
            (d["pac_pred"] >= UMBRAL_HTA).astype(int),
            f"Por Paciente (N={len(d['y_p'])})",
        ),
    ]
    etiquetas = [
        f"Normotenso\n(<{UMBRAL_HTA:.0f})",
        f"Hipertenso\n(>={UMBRAL_HTA:.0f})",
    ]
    fig, ejes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (yt, yp, titulo) in zip(ejes, pares, strict=True):
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        total = cm.sum() or 1
        ax.matshow(cm, cmap="Blues", alpha=0.85)
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() * 0.6 else "#1a202c"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({cm[i, j] / total * 100:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=14,
                    weight="bold",
                    color=color,
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(etiquetas)
        ax.set_yticklabels(etiquetas)
        ax.grid(False)
        ax.set_xlabel("Predicción del Modelo", labelpad=8)
        ax.set_ylabel("Condición Real", labelpad=8)
        ax.set_title(f"Matriz de Confusión\n{titulo}", pad=14)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _decaimiento(plt, res: dict[str, Any], out: Path) -> None:
    va = res["_datos"]["va"]
    agg = (
        va.groupby("distancia_calibracion")
        .agg(
            mae=("error_abs", "mean"),
            mae_base=("error_abs_base", "mean"),
            n=("error_abs", "size"),
        )
        .reset_index()
    )
    agg = agg[agg["n"] >= DIST_MIN_MUESTRAS]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        agg["distancia_calibracion"],
        agg["mae"],
        marker="o",
        color="#2b6cb0",
        lw=2.5,
        ms=7,
        label=f"Modelo {res['nombre_modelo']}",
    )
    ax.plot(
        agg["distancia_calibracion"],
        agg["mae_base"],
        marker="s",
        color="#805ad5",
        lw=1.6,
        ms=5,
        ls="--",
        alpha=0.85,
        label="Solo calibración",
    )
    ax.axhline(
        ESTANDAR_AAMI_MAE,
        color="#38a169",
        ls="--",
        label=f"Estándar AAMI ({ESTANDAR_AAMI_MAE:.1f} mmHg)",
    )
    ax.set_xlabel("Distancia desde la Calibración (Número de Ventanas de 10 s)")
    ax.set_ylabel("MAE de PAS (mmHg)")
    ax.set_title(
        "Estabilidad Temporal: Error en Función del Tiempo tras Calibrar", pad=12
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


FIGURAS = {
    "tabla_metricas_calibrado.png": _tabla,
    "roc_curva_calibrado.png": _roc,
    "pr_curva_calibrado.png": _pr,
    "bland_altman_calibrado.png": _bland_altman,
    "dispersion_pas_calibrado.png": _dispersion,
    "matriz_confusion_calibrado.png": _matrices,
    "decaimiento_error_calibrado.png": _decaimiento,
}


def generar_figuras(res: dict[str, Any], out_dir: Path) -> list[Path]:
    plt = _configurar_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)
    rutas = []
    for nombre, funcion in FIGURAS.items():
        ruta = out_dir / nombre
        funcion(plt, res, ruta)
        print(f"[+] {nombre} -> {ruta}")
        rutas.append(ruta)
    return rutas


def directorio_salida(split: str) -> Path:
    base = RAIZ / "results" / "modeling" / "fase3" / "calibrado"
    return base / ("figuras" if split == "val" else f"figuras_{split}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Modo calibrado: AUC/F1 de HTA y figuras definitivas."
    )
    p.add_argument(
        "--abt-dir", type=Path, default=RAIZ / "data" / "processed" / "pulsedb_abt"
    )
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--k-calibracion", type=int, default=K_CALIBRACION)
    p.add_argument("--modelo", choices=tuple(NOMBRE_MODELO), default=MODELO_DEFAULT)
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument("--solo-metricas", action="store_true", help="no genera figuras")
    args = p.parse_args(argv)

    if args.split == "test":
        print(
            "AVISO (R4): evaluando el TEST congelado. Debe hacerse una sola vez, al cierre."
        )

    from src.modeling.abt import cargar_abt

    print(f"[*] Cargando tabla analítica desde {args.abt_dir}...")
    abt = cargar_abt(args.abt_dir)
    res = evaluar(
        abt,
        split=args.split,
        k_calibracion=args.k_calibracion,
        tipo_modelo=args.modelo,
        semilla=args.semilla,
    )
    imprimir(res)

    out_dir = directorio_salida(args.split)
    guardar_json(res, out_dir.parent / f"metricas_hta_calibrado_{args.split}.json")
    if not args.solo_metricas:
        generar_figuras(res, out_dir)
        print(f"\n[✔] Figuras generadas en: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
