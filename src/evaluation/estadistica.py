from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def agregar_por_paciente(
    df: pd.DataFrame, col_y: str = "y_true", col_p: str = "y_pred"
) -> pd.DataFrame:
    d = df.assign(_err=(df[col_p] - df[col_y]).abs())
    g = d.groupby("subject_id", sort=True)
    return pd.DataFrame(
        {
            "y": g[col_y].mean(),
            "pred": g[col_p].mean(),
            "mae": g["_err"].mean(),
            "n": g.size(),
        }
    )


def metricas_regresion(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    from scipy.stats import pearsonr

    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    e = pred - y
    ae = np.abs(e)
    r = float("nan")
    if y.size > 2 and np.ptp(y) > 0 and np.ptp(pred) > 0:
        r = float(pearsonr(y, pred)[0])
    return {
        "mae": float(ae.mean()) if ae.size else float("nan"),
        "rmse": float(np.sqrt(np.mean(e**2))) if e.size else float("nan"),
        "me_sesgo": float(e.mean()) if e.size else float("nan"),
        "sd_error": float(e.std(ddof=1)) if e.size > 1 else float("nan"),
        "r_pearson": r,
        "pct_5": float(np.mean(ae <= 5)) if ae.size else float("nan"),
        "pct_10": float(np.mean(ae <= 10)) if ae.size else float("nan"),
        "pct_15": float(np.mean(ae <= 15)) if ae.size else float("nan"),
    }


def metricas_por_paciente(df: pd.DataFrame) -> dict[str, float]:
    ag = agregar_por_paciente(df)
    m = metricas_regresion(ag["y"].to_numpy(), ag["pred"].to_numpy())
    m["mae_paciente"] = float(ag["mae"].mean()) if len(ag) else float("nan")
    m["n_pacientes"] = float(len(ag))
    return m


def remuestrear_pacientes(
    df: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    sujetos = df["subject_id"].to_numpy()
    unicos, inversa = np.unique(sujetos, return_inverse=True)
    orden = np.argsort(inversa, kind="stable")
    cortes = np.searchsorted(inversa[orden], np.arange(unicos.size + 1))
    elegidos = rng.integers(0, unicos.size, size=unicos.size)
    idx = np.concatenate([orden[cortes[s] : cortes[s + 1]] for s in elegidos])
    tam = cortes[elegidos + 1] - cortes[elegidos]
    nuevos = np.repeat(
        [f"{unicos[s]}#{k}" for k, s in enumerate(elegidos)], tam
    )
    rs = df.iloc[idx].copy()
    rs["subject_id"] = nuevos
    return rs.reset_index(drop=True)


def bootstrap_por_paciente(
    df: pd.DataFrame,
    funcion: Callable[[pd.DataFrame], dict[str, float]],
    n: int = 1000,
    semilla: int = 0,
    alfa: float = 0.05,
) -> dict[str, tuple[float, float, float]]:
    rng = np.random.default_rng(semilla)
    est = funcion(df)
    muestras: dict[str, list[float]] = {k: [] for k in est}
    for _ in range(n):
        rs = remuestrear_pacientes(df, rng)
        try:
            valores = funcion(rs)
        except (ValueError, ZeroDivisionError):
            continue
        for k in muestras:
            muestras[k].append(float(valores.get(k, np.nan)))
    out: dict[str, tuple[float, float, float]] = {}
    for k, m in muestras.items():
        arr = np.asarray(m, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            out[k] = (float(est[k]), float("nan"), float("nan"))
        else:
            out[k] = (
                float(est[k]),
                float(np.percentile(arr, 100 * alfa / 2)),
                float(np.percentile(arr, 100 * (1 - alfa / 2))),
            )
    return out


def bootstrap_por_ventana(
    df: pd.DataFrame,
    funcion: Callable[[pd.DataFrame], dict[str, float]],
    n: int = 1000,
    semilla: int = 0,
    alfa: float = 0.05,
) -> dict[str, tuple[float, float, float]]:
    rng = np.random.default_rng(semilla)
    est = funcion(df)
    muestras: dict[str, list[float]] = {k: [] for k in est}
    for _ in range(n):
        rs = df.iloc[rng.integers(0, len(df), size=len(df))]
        for k, v in funcion(rs).items():
            muestras[k].append(float(v))
    return {
        k: (
            float(est[k]),
            float(np.nanpercentile(m, 100 * alfa / 2)),
            float(np.nanpercentile(m, 100 * (1 - alfa / 2))),
        )
        for k, m in muestras.items()
    }


def ic_a_dict(ic: dict[str, tuple[float, float, float]]) -> dict[str, dict[str, float]]:
    return {k: {"est": v[0], "li": v[1], "ls": v[2]} for k, v in ic.items()}
