from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PRESUPUESTO_POR_PACIENTE: float = 50.0


def inventario_capas(modelo: Any) -> pd.DataFrame:
    filas = [
        {
            "capa": nombre,
            "n_parametros": int(p.numel()),
            "forma": "x".join(str(d) for d in p.shape),
        }
        for nombre, p in modelo.named_parameters()
        if p.requires_grad
    ]
    df = pd.DataFrame(filas)
    return df.sort_values("n_parametros", ascending=False).reset_index(drop=True)


def _grupo_de(nombre: str) -> str:
    partes = nombre.split(".")
    return ".".join(partes[:-1]) if len(partes) > 1 else nombre


def normas_por_capa(modelo: Any) -> dict[str, dict[str, float]]:
    acum: dict[str, dict[str, float]] = {}
    for nombre, p in modelo.named_parameters():
        if not p.requires_grad:
            continue
        g = acum.setdefault(_grupo_de(nombre), {"w2": 0.0, "g2": 0.0, "n": 0.0})
        g["w2"] += float(p.detach().pow(2).sum().item())
        if p.grad is not None:
            g["g2"] += float(p.grad.detach().pow(2).sum().item())
        g["n"] += float(p.numel())
    return {
        capa: {
            "norma_pesos": float(np.sqrt(v["w2"])),
            "norma_gradiente": float(np.sqrt(v["g2"])),
            "n_parametros": int(v["n"]),
        }
        for capa, v in acum.items()
    }


def historial_a_tabla(historial: list[dict[str, Any]]) -> pd.DataFrame:
    filas = [
        {"epoca": e["epoca"], "capa": capa, **vals}
        for e in historial
        for capa, vals in e["capas"].items()
    ]
    return pd.DataFrame(filas)


def diagnosticar(
    tabla: pd.DataFrame,
    mejor_epoca: int,
    n_pacientes_train: int,
    presupuesto: float = PRESUPUESTO_POR_PACIENTE,
) -> dict[str, Any]:
    if tabla.empty:
        return {"capas": [], "mensaje": "Sin historial de capas."}
    ultima = int(tabla["epoca"].max())
    por_capa: list[dict[str, Any]] = []
    for capa, g in tabla.groupby("capa"):
        g = g.sort_values("epoca")
        serie = g.set_index("epoca")["norma_pesos"]
        w_ini = float(serie.iloc[0])
        w_mejor = float(serie.loc[: max(mejor_epoca, serie.index[0])].iloc[-1])
        w_fin = float(serie.iloc[-1])
        grad_medio = float(g["norma_gradiente"].mean())
        grad_final = float(g.sort_values("epoca")["norma_gradiente"].iloc[-1])
        crecimiento_post = (w_fin - w_mejor) / w_mejor if w_mejor > 0 else 0.0
        crecimiento_total = (w_fin - w_ini) / w_ini if w_ini > 0 else 0.0
        if grad_medio < 1e-6:
            estado = "inactiva"
        elif ultima > mejor_epoca and crecimiento_post > 0.10:
            estado = "memoriza"
        elif crecimiento_total > 1.0:
            estado = "crece_mucho"
        else:
            estado = "estable"
        por_capa.append(
            {
                "capa": capa,
                "n_parametros": int(g["n_parametros"].iloc[0]),
                "norma_inicial": round(w_ini, 4),
                "norma_mejor_epoca": round(w_mejor, 4),
                "norma_final": round(w_fin, 4),
                "crecimiento_tras_mejor_epoca_pct": round(100 * crecimiento_post, 1),
                "crecimiento_total_pct": round(100 * crecimiento_total, 1),
                "gradiente_medio": float(f"{grad_medio:.3g}"),
                "gradiente_final": float(f"{grad_final:.3g}"),
                "estado": estado,
            }
        )
    por_capa.sort(key=lambda d: d["crecimiento_tras_mejor_epoca_pct"], reverse=True)

    total = int(sum(c["n_parametros"] for c in por_capa))
    por_paciente = total / max(n_pacientes_train, 1)
    capacidad = "excesiva" if por_paciente > presupuesto else "razonable"
    memorizan = [c["capa"] for c in por_capa if c["estado"] == "memoriza"]
    inactivas = [c["capa"] for c in por_capa if c["estado"] == "inactiva"]

    encabezado = (
        f"{total:,} parámetros entrenables entre {n_pacientes_train} pacientes de "
        f"entrenamiento = {por_paciente:,.0f} por paciente (capacidad {capacidad}; "
        f"referencia: {presupuesto:.0f})."
    )
    partes = [encabezado]
    if capacidad == "excesiva":
        objetivo = int(presupuesto * n_pacientes_train)
        partes.append(
            f"Para estos datos la red debería rondar los {objetivo:,} parámetros: "
            "reduzca unidades/capas o espere a tener más pacientes."
        )
    if memorizan:
        partes.append(
            "Capas que siguen creciendo DESPUÉS de la mejor época (memorizan): "
            + ", ".join(memorizan[:4])
            + ". Encójalas o súbales dropout/weight decay."
        )
    if inactivas:
        partes.append(
            "Capas sin gradiente (no aprenden): " + ", ".join(inactivas[:4]) + "."
        )
    if not memorizan and not inactivas and capacidad == "razonable":
        partes.append("Ninguna capa muestra memorización ni inactividad.")
    return {
        "capas": por_capa,
        "n_parametros": total,
        "n_pacientes_train": int(n_pacientes_train),
        "parametros_por_paciente": round(por_paciente, 1),
        "capacidad": capacidad,
        "capas_que_memorizan": memorizan,
        "capas_inactivas": inactivas,
        "mensaje": " ".join(partes),
    }


def figura_pesos(
    tabla: pd.DataFrame, mejor_epoca: int, ruta: Path, titulo: str = ""
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    capas = sorted(tabla["capa"].unique())
    cmap = plt.get_cmap("tab10" if len(capas) <= 10 else "tab20")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for i, capa in enumerate(capas):
        g = tabla[tabla["capa"] == capa].sort_values("epoca")
        color = cmap(i % cmap.N)
        ax1.plot(g["epoca"], g["norma_pesos"], color=color, label=capa, lw=1.4)
        ax2.plot(g["epoca"], g["norma_gradiente"], color=color, label=capa, lw=1.4)
    for ax, etiqueta in (
        (ax1, "Norma L2 de los pesos"),
        (ax2, "Norma L2 del gradiente"),
    ):
        ax.axvline(mejor_epoca, ls=":", color="black", lw=1.2)
        ax.set_xlabel("época")
        ax.set_ylabel(etiqueta)
    ax1.set_title("Pesos por capa\n(crecer tras la línea = memorizar)", fontsize=10)
    ax2.set_title("Gradiente por capa\n(plano en ~0 = capa inactiva)", fontsize=10)
    ax2.set_yscale("log")
    ax1.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle(
        titulo or "Diagnóstico de capas · línea punteada: mejor época de validación"
    )
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ruta
