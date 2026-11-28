from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import SEMILLA_DEFAULT, ConfigFase3

FRACCIONES_DEFAULT: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)

TEXTO_ESTADO: dict[str, str] = {
    "sobreajuste_sin_generalizacion": "Sobreajuste: memoriza el entrenamiento y no generaliza",
    "subajuste": "Subajuste: no aprende ni en entrenamiento",
    "sobreajuste_tardio": "Sobreajuste tardío: conviene parada temprana",
    "varianza_alta": "Varianza alta: brecha grande entre entrenamiento y validación",
    "ajuste_adecuado": "Ajuste adecuado",
}


def preparar_train_val(
    abt: pd.DataFrame, target: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    from src.modeling.pipeline import ajustar, construir_pipeline, transformar

    cols = sorted(c for c in abt.columns if c.startswith("feat_"))
    train = abt[abt["split"] == "train"]
    val = abt[abt["split"] == "val"]
    if train.empty or val.empty:
        raise ValueError("La ABT necesita ventanas en 'train' y en 'val'.")
    pipe = ajustar(construir_pipeline(tuple(cols)), train[cols])
    Xtr = transformar(pipe, train[cols]).to_numpy(dtype=np.float32)
    Xva = transformar(pipe, val[cols]).to_numpy(dtype=np.float32)
    return (
        Xtr,
        train[target].to_numpy(dtype=float),
        Xva,
        val[target].to_numpy(dtype=float),
        cols,
    )


def diagnosticar(
    mae_train: list[float] | np.ndarray,
    mae_val: list[float] | np.ndarray,
    mae_dummy_val: float,
    mae_dummy_train: float,
    unidad: str = "época",
) -> dict[str, Any]:
    tr = np.asarray(mae_train, dtype=float)
    va = np.asarray(mae_val, dtype=float)
    n = len(va)
    i_mejor = int(np.nanargmin(va))
    val_min, val_fin, tr_fin = float(va[i_mejor]), float(va[-1]), float(tr[-1])
    brecha = val_fin - tr_fin
    info: dict[str, Any] = {
        "unidad": unidad,
        "mejor_punto": i_mejor + 1,
        "mae_val_min": round(val_min, 3),
        "mae_val_final": round(val_fin, 3),
        "mae_train_final": round(tr_fin, 3),
        "brecha_final": round(brecha, 3),
        "mae_dummy_val": round(mae_dummy_val, 3),
        "mae_dummy_train": round(mae_dummy_train, 3),
    }
    if val_min >= 0.97 * mae_dummy_val:
        if tr_fin < 0.70 * mae_dummy_train:
            estado = "sobreajuste_sin_generalizacion"
            msg = (
                f"SOBREAJUSTE: en entrenamiento el error baja a {tr_fin:.1f} mmHg, "
                f"pero en validación nunca mejora a predecir la media "
                f"({val_min:.1f} vs {mae_dummy_val:.1f} mmHg). El modelo memoriza a los "
                "pacientes de entrenamiento y no generaliza a pacientes nuevos."
            )
        else:
            estado = "subajuste"
            msg = (
                f"SUBAJUSTE: ni en entrenamiento ({tr_fin:.1f}) ni en validación "
                f"({val_min:.1f}) mejora claramente a predecir la media "
                f"({mae_dummy_val:.1f} mmHg). Las características no explican la PAS."
            )
    elif i_mejor + 1 < 0.8 * n and val_fin > 1.05 * val_min:
        estado = "sobreajuste_tardio"
        msg = (
            f"SOBREAJUSTE desde la {unidad} {i_mejor + 1}: la validación llega a "
            f"{val_min:.1f} mmHg y luego empeora hasta {val_fin:.1f} mientras el "
            f"entrenamiento sigue bajando ({tr_fin:.1f}). Detener en la {unidad} "
            f"{i_mejor + 1} (parada temprana) o regularizar más."
        )
    elif val_fin > 0 and brecha / val_fin > 0.30:
        estado = "varianza_alta"
        msg = (
            f"VARIANZA ALTA: validación {val_fin:.1f} vs entrenamiento {tr_fin:.1f} "
            "mmHg. Generaliza algo, pero hay brecha grande: más pacientes o más "
            "regularización."
        )
    else:
        estado = "ajuste_adecuado"
        msg = (
            f"AJUSTE ADECUADO: validación {val_fin:.1f} y entrenamiento {tr_fin:.1f} "
            f"mmHg, ambos por debajo del dummy ({mae_dummy_val:.1f})."
        )
    info.update({"estado": estado, "mensaje": msg})
    return info


def curva_mlp(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    *,
    epocas: int = 300,
    paciencia: int | None = None,
    semilla: int = SEMILLA_DEFAULT,
    verbose_cada: int = 25,
) -> pd.DataFrame:
    from src.modeling.advanced import MlpTorch

    mlp = MlpTorch(
        epocas=epocas,
        semilla=semilla,
        paciencia=paciencia,
        verbose_cada=verbose_cada,
        peso_decay=1e-3,
    )
    mlp.fit(Xtr, ytr, X_val=Xva, y_val=yva)
    return pd.DataFrame(mlp.historial_)


def curva_lightgbm(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    *,
    n_arboles: int = 600,
    tasa: float = 0.03,
    semilla: int = SEMILLA_DEFAULT,
) -> pd.DataFrame:
    from lightgbm import LGBMRegressor

    m = LGBMRegressor(
        n_estimators=n_arboles,
        learning_rate=tasa,
        num_leaves=15,
        min_child_samples=20,
        random_state=semilla,
        n_jobs=-1,
        verbosity=-1,
    )
    m.fit(
        Xtr,
        ytr,
        eval_X=(Xtr, Xva),
        eval_y=(ytr, yva),
        eval_names=["train", "val"],
        eval_metric="l1",
    )
    hist = m.evals_result_
    return pd.DataFrame(
        {
            "iteracion": np.arange(1, n_arboles + 1),
            "mae_train": hist["train"]["l1"],
            "mae_val": hist["val"]["l1"],
        }
    )


def curva_tamano_muestra(
    abt: pd.DataFrame,
    target: str,
    *,
    fracciones: tuple[float, ...] = FRACCIONES_DEFAULT,
    semilla: int = SEMILLA_DEFAULT,
) -> pd.DataFrame:
    from lightgbm import LGBMRegressor
    from sklearn.linear_model import Ridge

    from src.modeling.pipeline import ajustar, construir_pipeline, transformar

    cols = sorted(c for c in abt.columns if c.startswith("feat_"))
    train = abt[abt["split"] == "train"]
    val = abt[abt["split"] == "val"]
    sujetos = np.array(sorted(train["subject_id"].astype(str).unique()))
    orden = np.random.default_rng(semilla).permutation(sujetos)
    fabricas = {
        "Ridge": lambda: Ridge(alpha=10.0),
        "LightGBM": lambda: LGBMRegressor(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            random_state=semilla,
            n_jobs=-1,
            verbosity=-1,
        ),
    }
    filas: list[dict[str, Any]] = []
    for frac in fracciones:
        k = max(2, round(frac * len(orden)))
        sub = train[train["subject_id"].astype(str).isin(set(orden[:k]))]
        pipe = ajustar(construir_pipeline(tuple(cols)), sub[cols])
        Xs = transformar(pipe, sub[cols]).to_numpy(dtype=float)
        Xv = transformar(pipe, val[cols]).to_numpy(dtype=float)
        ys, yv = sub[target].to_numpy(float), val[target].to_numpy(float)
        dummy = float(np.mean(np.abs(yv - ys.mean())))
        for nombre, fab in fabricas.items():
            m = fab()
            m.fit(Xs, ys)
            filas.append(
                {
                    "fraccion": frac,
                    "n_pacientes": int(k),
                    "n_ventanas": len(sub),
                    "modelo": nombre,
                    "mae_train": float(np.mean(np.abs(m.predict(Xs) - ys))),
                    "mae_val": float(np.mean(np.abs(m.predict(Xv) - yv))),
                    "mae_dummy_val": dummy,
                }
            )
    return pd.DataFrame(filas)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figura_epocas(
    hist: pd.DataFrame,
    eje: str,
    titulo: str,
    dummy_val: float,
    diag: dict[str, Any],
    ruta: Path,
) -> Path:
    plt = _plt()
    con_perdida = "perdida_train" in hist
    fig, axes = plt.subplots(
        1, 2 if con_perdida else 1, figsize=(12 if con_perdida else 7, 4.5)
    )
    axes = np.atleast_1d(axes)
    ax = axes[0]
    x = hist[eje]
    ax.plot(x, hist["mae_train"], label="Entrenamiento", color="#1f77b4")
    ax.plot(x, hist["mae_val"], label="Validación (pacientes nuevos)", color="#d62728")
    ax.axhline(
        dummy_val, ls="--", color="gray", label=f"Predecir la media ({dummy_val:.1f})"
    )
    mejor = int(np.nanargmin(hist["mae_val"].to_numpy()))
    ax.axvline(
        x.iloc[mejor],
        ls=":",
        color="black",
        label=f"Mejor validación ({x.iloc[mejor]})",
    )
    ax.set_xlabel(
        eje.replace("epoca", "época").replace("iteracion", "iteración (árbol)")
    )
    ax.set_ylabel("MAE de PAS (mmHg)")
    ax.set_title("Error absoluto medio")
    ax.legend(fontsize=8)
    if con_perdida:
        ax2 = axes[1]
        ax2.plot(x, hist["perdida_train"], label="Entrenamiento", color="#1f77b4")
        ax2.plot(x, hist["perdida_val"], label="Validación", color="#d62728")
        ax2.set_xlabel("época")
        ax2.set_ylabel("Pérdida MSE (PAS normalizada)")
        ax2.set_title("Pérdida")
        ax2.legend(fontsize=8)
    fig.suptitle(
        f"{titulo}\n{TEXTO_ESTADO.get(diag['estado'], diag['estado'])}", fontsize=11
    )
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ruta


def figura_tamano(df: pd.DataFrame, ruta: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    colores = {"Ridge": "#2ca02c", "LightGBM": "#9467bd"}
    for modelo, g in df.groupby("modelo"):
        c = colores.get(modelo, None)
        ax.plot(
            g["n_pacientes"],
            g["mae_train"],
            "o--",
            color=c,
            label=f"{modelo} · entrenamiento",
        )
        ax.plot(
            g["n_pacientes"],
            g["mae_val"],
            "o-",
            color=c,
            label=f"{modelo} · validación",
        )
    d = df.drop_duplicates("n_pacientes")
    ax.plot(
        d["n_pacientes"],
        d["mae_dummy_val"],
        "k:",
        label="Predecir la media (validación)",
    )
    ax.set_xlabel("Pacientes de entrenamiento")
    ax.set_ylabel("MAE de PAS (mmHg)")
    ax.set_title("Curva de aprendizaje por tamaño de muestra")
    ax.set_xticks(sorted(df["n_pacientes"].unique()))
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ruta


def ejecutar(
    abt: pd.DataFrame,
    cfg: ConfigFase3,
    *,
    epocas: int = 300,
    usar_mlp: bool = True,
) -> dict[str, Any]:
    cfg.preparar_salidas()
    target = cfg.target
    Xtr, ytr, Xva, yva, cols = preparar_train_val(abt, target)
    dummy_val = float(np.mean(np.abs(yva - ytr.mean())))
    dummy_train = float(np.mean(np.abs(ytr - ytr.mean())))
    n_pac = abt.groupby("split")["subject_id"].nunique().to_dict()
    print(
        f"[curvas] train {len(ytr)} ventanas / {n_pac.get('train', 0)} pacientes · "
        f"val {len(yva)} ventanas / {n_pac.get('val', 0)} pacientes · "
        f"{len(cols)} características · MAE de predecir la media: "
        f"val {dummy_val:.2f} mmHg",
        flush=True,
    )
    resumen: dict[str, Any] = {
        "n_train": len(ytr),
        "n_val": len(yva),
        "pacientes": {str(k): int(v) for k, v in n_pac.items()},
        "n_caracteristicas": len(cols),
        "mae_dummy_val": dummy_val,
        "mae_dummy_train": dummy_train,
    }

    if usar_mlp:
        try:
            import torch  # noqa: F401

            print(f"[curvas] MLP · {epocas} épocas (train vs val):", flush=True)
            h = curva_mlp(Xtr, ytr, Xva, yva, epocas=epocas, semilla=cfg.semilla)
            h.to_csv(cfg.out_base / "curva_epocas_mlp.csv", index=False)
            d = diagnosticar(
                h["mae_train"], h["mae_val"], dummy_val, dummy_train, "época"
            )
            figura_epocas(
                h,
                "epoca",
                "MLP (PyTorch): entrenamiento vs validación",
                dummy_val,
                d,
                cfg.figura_dir / "curva_epocas_mlp.png",
            )
            resumen["mlp"] = d
            print(f"[curvas] MLP → {d['mensaje']}", flush=True)
        except ImportError:
            resumen["mlp"] = {
                "estado": "no_disponible",
                "mensaje": "torch no instalado",
            }
            print("[curvas] MLP omitido: torch no está instalado.", flush=True)

    try:
        print("[curvas] LightGBM · 600 iteraciones (train vs val):", flush=True)
        g = curva_lightgbm(Xtr, ytr, Xva, yva, semilla=cfg.semilla)
        g.to_csv(cfg.out_base / "curva_iteraciones_lightgbm.csv", index=False)
        for _, fila in g[g["iteracion"].isin([1, 50, 100, 200, 400, 600])].iterrows():
            print(
                f"    iteración {int(fila['iteracion']):4d} · MAE train "
                f"{fila['mae_train']:6.2f} · MAE val {fila['mae_val']:6.2f} mmHg",
                flush=True,
            )
        d = diagnosticar(
            g["mae_train"], g["mae_val"], dummy_val, dummy_train, "iteración"
        )
        figura_epocas(
            g,
            "iteracion",
            "LightGBM: entrenamiento vs validación",
            dummy_val,
            d,
            cfg.figura_dir / "curva_iteraciones_lightgbm.png",
        )
        resumen["lightgbm"] = d
        print(f"[curvas] LightGBM → {d['mensaje']}", flush=True)
    except ImportError:
        resumen["lightgbm"] = {
            "estado": "no_disponible",
            "mensaje": "lightgbm no instalado",
        }

    t = curva_tamano_muestra(abt, target, semilla=cfg.semilla)
    t.to_csv(cfg.out_base / "curva_tamano_muestra.csv", index=False)
    figura_tamano(t, cfg.figura_dir / "curva_tamano_muestra.png")
    print("[curvas] Tamaño de muestra (MAE mmHg):", flush=True)
    print(
        t.pivot_table(
            index="n_pacientes", columns="modelo", values=["mae_train", "mae_val"]
        )
        .round(2)
        .to_string(),
        flush=True,
    )
    resumen["tamano_muestra"] = t.to_dict(orient="records")

    (cfg.out_base / "curvas_aprendizaje.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    return resumen


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FASE 3 - Bloque 9: curvas de aprendizaje")
    p.add_argument("--abt-dir", type=Path, default=None)
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument("--epocas", type=int, default=300)
    p.add_argument("--no-mlp", action="store_true")
    args = p.parse_args(argv)
    from src.modeling.abt import cargar_abt

    cfg = ConfigFase3(
        semilla=args.semilla, abt_dir=args.abt_dir or ConfigFase3().abt_dir
    )
    ejecutar(cargar_abt(cfg.abt_dir), cfg, epocas=args.epocas, usar_mlp=not args.no_mlp)
    print(f"[curvas] resultados en {cfg.out_base}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
