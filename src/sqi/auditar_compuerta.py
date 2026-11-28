from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.filters import FilterConfig, apply_filter_chain
from src.sqi.quality_assessment import (
    SQIThresholds,
    assess_window,
    compute_psqi,
    umbrales_anteriores,
)

FS: float = 125.0
RECHAZO_GLOBAL_MAX: float = 0.25
COCIENTE_ESTRATOS_MAX: float = 1.25
DIFERENCIA_ESTRATOS_MAX: float = 0.10
N_MIN_ESTRATO: int = 10
N_MIN_SUJETOS: int = 3
BARRIDO_PSQI: tuple[float, ...] = tuple(
    round(x, 2) for x in np.arange(0.30, 0.701, 0.05)
)
REJILLA_REPRODUCCION: dict[str, tuple[float, ...]] = {
    "psqi_min": (0.40, 0.45, 0.50, 0.55, 0.60),
    "bsqi_min": (0.70, 0.85),
    "ksqi_min": (4.0, 5.0),
}
BORDES_PAS: tuple[float, ...] = (0.0, 100.0, 140.0, 160.0, 400.0)
ETIQUETAS_PAS: tuple[str, ...] = ("<100", "100-139", "140-159", ">=160")
BORDES_EDAD: tuple[float, ...] = (0.0, 65.0, 200.0)
ETIQUETAS_EDAD: tuple[str, ...] = ("<65", ">=65")


def cargar_csv_muestra(muestra: Path) -> pd.DataFrame:
    from src.modeling.abt import _cargar_ventanas

    df = _cargar_ventanas(Path(muestra))
    df["subject_id"] = df["subject_id"].astype(str)
    for col in ("quality_flag", "psqi", "sbp_mmhg", "age", "win_index"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "failed_criteria" not in df.columns:
        df["failed_criteria"] = ""
    df["failed_criteria"] = df["failed_criteria"].fillna("").astype(str)
    return df.sort_values(["subject_id", "win_index"]).reset_index(drop=True)


@dataclass
class Emparejamiento:
    tabla: pd.DataFrame
    senales: np.ndarray
    descartes: list[dict[str, Any]]


def emparejar(muestra: Path, fs: float = FS) -> Emparejamiento:
    df = cargar_csv_muestra(muestra)
    dir_npy = Path(muestra) / "ventanas_npy"
    cfg = FilterConfig(fs)
    anterior = umbrales_anteriores()
    filas: list[dict[str, Any]] = []
    senales: list[np.ndarray] = []
    descartes: list[dict[str, Any]] = []

    for ruta in sorted(dir_npy.glob("*.npy")):
        sujeto, _, clase = ruta.stem.rpartition("_")
        if clase not in ("aceptadas", "rechazadas"):
            continue
        del_sujeto = df[df["subject_id"] == sujeto]
        if clase == "aceptadas":
            candidatas = del_sujeto[del_sujeto["quality_flag"] == 0]
        else:
            candidatas = del_sujeto[
                (del_sujeto["quality_flag"] == 1)
                & (del_sujeto["failed_criteria"] != "no_finito")
            ]
        crudas = np.load(ruta)
        if candidatas.empty or len(candidatas) < len(crudas):
            descartes.append(
                {"sujeto": sujeto, "clase": clase, "motivo": "faltan filas en el CSV"}
            )
            continue
        elegidas = candidatas.iloc[: len(crudas)]
        peso = len(candidatas) / len(crudas)
        grupo_filas, grupo_senales, coincide = [], [], True
        for (_, fila), cruda in zip(elegidas.iterrows(), crudas, strict=True):
            filtrada = apply_filter_chain(np.asarray(cruda, float), cfg).signal
            psqi_ant = compute_psqi(
                filtrada, fs, anterior.psqi_num_band, anterior.psqi_den_band
            )
            if not np.isclose(psqi_ant, fila["psqi"], rtol=1e-6, atol=1e-9):
                coincide = False
                break
            grupo_filas.append(
                {
                    "subject_id": sujeto,
                    "win_index": int(fila["win_index"]),
                    "clase_guardada": clase,
                    "failed_criteria_guardado": fila["failed_criteria"],
                    "sbp_mmhg": float(fila["sbp_mmhg"]),
                    "age": float(fila["age"]),
                    "peso": peso,
                }
            )
            grupo_senales.append(np.asarray(cruda, float))
        if not coincide:
            descartes.append(
                {
                    "sujeto": sujeto,
                    "clase": clase,
                    "motivo": "el pSQI recalculado no coincide con el CSV",
                }
            )
            continue
        filas += grupo_filas
        senales += grupo_senales

    tabla = pd.DataFrame(filas)
    matriz = np.vstack(senales) if senales else np.empty((0, int(10 * fs)))
    return Emparejamiento(tabla, matriz, descartes)


def calcular_indices(senales: np.ndarray, fs: float = FS) -> pd.DataFrame:
    cfg = FilterConfig(fs)
    ant = umbrales_anteriores()
    nueva = SQIThresholds()
    filas = []
    for cruda in senales:
        x = apply_filter_chain(np.asarray(cruda, float), cfg).signal
        q = assess_window(x, fs, ant)
        filas.append(
            {
                "bsqi": q.bsqi,
                "ksqi": q.ksqi,
                "psqi_anterior": q.psqi,
                "psqi_nuevo": compute_psqi(
                    x, fs, nueva.psqi_num_band, nueva.psqi_den_band
                ),
            }
        )
    return pd.DataFrame(filas)


def bandera(
    indices: pd.DataFrame,
    columna_psqi: str,
    psqi_min: float,
    bsqi_min: float,
    ksqi_min: float,
) -> np.ndarray:
    return (
        (indices["bsqi"] < bsqi_min)
        | (indices["ksqi"] < ksqi_min)
        | (indices[columna_psqi] < psqi_min)
    ).to_numpy(dtype=int)


def criterios_recalculados(
    flags: np.ndarray,
    indices: pd.DataFrame,
    columna_psqi: str,
    psqi_min: float,
    bsqi_min: float,
    ksqi_min: float,
) -> dict[str, int]:
    rech = flags == 1
    return {
        "bSQI": int((rech & (indices["bsqi"] < bsqi_min).to_numpy()).sum()),
        "kSQI": int((rech & (indices["ksqi"] < ksqi_min).to_numpy()).sum()),
        "pSQI": int((rech & (indices[columna_psqi] < psqi_min).to_numpy()).sum()),
    }


def criterios_guardados(tabla: pd.DataFrame) -> dict[str, int]:
    rech = tabla["clase_guardada"] == "rechazadas"
    motivos = tabla.loc[rech, "failed_criteria_guardado"].astype(str)
    return {c: int(motivos.str.contains(c).sum()) for c in ("bSQI", "kSQI", "pSQI")}


def reproduccion_umbrales(
    indices: pd.DataFrame, clase_guardada: np.ndarray
) -> list[dict[str, Any]]:
    filas = []
    rejilla = REJILLA_REPRODUCCION
    for p, b, k in itertools.product(
        rejilla["psqi_min"], rejilla["bsqi_min"], rejilla["ksqi_min"]
    ):
        flags = bandera(indices, "psqi_anterior", p, b, k)
        filas.append(
            {
                "psqi_min": p,
                "bsqi_min": b,
                "ksqi_min": k,
                "coincidencia": round(float((flags == clase_guardada).mean()), 4),
            }
        )
    return sorted(filas, key=lambda f: f["coincidencia"], reverse=True)


def tasas_por_grupo(
    flags: np.ndarray,
    grupos: pd.Series,
    pesos: np.ndarray,
    sujetos: pd.Series | None = None,
    n_min: int = N_MIN_ESTRATO,
    n_min_sujetos: int = N_MIN_SUJETOS,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    g = np.asarray(grupos.astype(str))
    s = None if sujetos is None else np.asarray(sujetos.astype(str))
    for nombre in pd.unique(g):
        sel = g == nombre
        w = pesos[sel]
        n_suj = len(set(s[sel])) if s is not None else None
        entra = bool(sel.sum() >= n_min) and (n_suj is None or n_suj >= n_min_sujetos)
        por_paciente = None
        if s is not None:
            tasas_pac = [
                float(np.sum(w[s[sel] == p] * flags[sel][s[sel] == p]))
                / float(np.sum(w[s[sel] == p]))
                for p in sorted(set(s[sel]))
                if np.sum(w[s[sel] == p]) > 0
            ]
            por_paciente = float(np.mean(tasas_pac)) if tasas_pac else 0.0
        out[str(nombre)] = {
            "n_ventanas": int(sel.sum()),
            "n_sujetos": n_suj,
            "rechazo": float(np.sum(w * flags[sel]) / np.sum(w)) if w.sum() else 0.0,
            "rechazo_por_paciente": por_paciente,
            "entra_al_cociente": entra,
        }
    return out


def cociente(tasas: dict[str, dict[str, Any]]) -> float:
    valores = [t["rechazo"] for t in tasas.values() if t["entra_al_cociente"]]
    if len(valores) < 2:
        return float("nan")
    lo, hi = min(valores), max(valores)
    if hi == 0.0:
        return 1.0
    return float("inf") if lo == 0.0 else float(hi / lo)


def diferencia(tasas: dict[str, dict[str, Any]]) -> float:
    valores = [t["rechazo"] for t in tasas.values() if t["entra_al_cociente"]]
    if len(valores) < 2:
        return float("nan")
    return float(max(valores) - min(valores))


def _redondear(x: float, n: int = 3) -> float:
    return round(x, n) if np.isfinite(x) else x


def resumir_configuracion(
    nombre: str,
    flags: np.ndarray,
    tabla: pd.DataFrame,
    criterios: dict[str, int],
    psqi: dict[str, Any],
) -> dict[str, Any]:
    pesos = tabla["peso"].to_numpy(dtype=float)
    sujetos = tabla["subject_id"]
    pas = pd.cut(
        tabla["sbp_mmhg"], BORDES_PAS, labels=ETIQUETAS_PAS, right=False
    ).astype(str)
    edad = pd.cut(tabla["age"], BORDES_EDAD, labels=ETIQUETAS_EDAD, right=False).astype(
        str
    )
    por_pas = tasas_por_grupo(flags, pas, pesos, sujetos)
    por_edad = tasas_por_grupo(flags, edad, pesos, sujetos)
    global_ = float(np.sum(pesos * flags) / np.sum(pesos))
    c_pas, d_pas = cociente(por_pas), diferencia(por_pas)
    ok_global = bool(global_ <= RECHAZO_GLOBAL_MAX)
    ok_cociente = bool(np.isfinite(c_pas) and c_pas <= COCIENTE_ESTRATOS_MAX)
    ok_diferencia = bool(np.isfinite(d_pas) and d_pas <= DIFERENCIA_ESTRATOS_MAX)
    return {
        "configuracion": nombre,
        "psqi": psqi,
        "rechazo_global": round(global_, 4),
        "rechazo_global_sin_ponderar": round(float(flags.mean()), 4),
        "por_estrato_pas": {
            k: por_pas[k] | {"rechazo": round(por_pas[k]["rechazo"], 4)}
            for k in ETIQUETAS_PAS
            if k in por_pas
        },
        "por_edad": {
            k: por_edad[k] | {"rechazo": round(por_edad[k]["rechazo"], 4)}
            for k in ETIQUETAS_EDAD
            if k in por_edad
        },
        "cociente_estratos_pas": _redondear(c_pas),
        "diferencia_estratos_pas_pp": _redondear(100 * d_pas, 1),
        "cociente_edad": _redondear(cociente(por_edad)),
        "diferencia_edad_pp": _redondear(100 * diferencia(por_edad), 1),
        "rechazos_por_criterio": criterios,
        "cumple": ok_global and (ok_cociente or ok_diferencia),
        "detalle_criterios": {
            "rechazo_global_<=_25pct": ok_global,
            "cociente_pas_<=_1.25": ok_cociente,
            "diferencia_pas_<=_10pp": ok_diferencia,
        },
    }


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figura_estratos(anterior: dict, nueva: dict, ruta: Path) -> Path:
    plt = _plt()
    grupos = [("PAS " + k, "por_estrato_pas", k) for k in ETIQUETAS_PAS] + [
        ("edad " + k, "por_edad", k) for k in ETIQUETAS_EDAD
    ]
    grupos = [g for g in grupos if g[2] in anterior[g[1]]]
    y = np.arange(len(grupos))[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for desfase, res, color, etiqueta in (
        (0.2, anterior, "#eb6834", "Compuerta con la que se generó la muestra"),
        (
            -0.2,
            nueva,
            "#2a78d6",
            f"Nueva (pSQI 5-40 Hz >= {nueva['psqi']['umbral']:.2f})",
        ),
    ):
        vals = [100 * res[d][k]["rechazo"] for _, d, k in grupos]
        ax.barh(y + desfase, vals, height=0.38, color=color, label=etiqueta)
        for yi, v in zip(y + desfase, vals, strict=True):
            ax.text(v + 0.8, yi, f"{v:.1f} %", va="center", fontsize=7)
    etiquetas = [
        f"{n}\n({anterior[d][k]['n_ventanas']} v · {anterior[d][k]['n_sujetos']} s)"
        for n, d, k in grupos
    ]
    ax.set_yticks(y, etiquetas, fontsize=7.5)
    ax.axvline(100 * RECHAZO_GLOBAL_MAX, ls="--", color="gray", lw=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Ventanas rechazadas (%, ponderado a la muestra completa)")
    ax.set_title(
        "Rechazo por estrato: compuerta de la muestra vs nueva  (v = ventanas, "
        "s = sujetos)\n"
        f"global {100 * anterior['rechazo_global']:.1f} % -> "
        f"{100 * nueva['rechazo_global']:.1f} %  ·  diferencia entre estratos de "
        f"PAS {anterior['diferencia_estratos_pas_pp']} -> "
        f"{nueva['diferencia_estratos_pas_pp']} puntos",
        fontsize=9.5,
        loc="left",
    )
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta


def figura_barrido(barrido: list[dict[str, Any]], ruta: Path) -> Path:
    plt = _plt()
    u = [b["psqi"]["umbral"] for b in barrido]
    glob = [100 * b["rechazo_global"] for b in barrido]
    dif = [b["diferencia_estratos_pas_pp"] for b in barrido]
    fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
    ax1.plot(u, glob, "o-", color="#2a78d6", label="Rechazo global")
    ax1.plot(u, dif, "s-", color="#eb6834", label="Diferencia entre estratos de PAS")
    ax1.axhline(100 * RECHAZO_GLOBAL_MAX, ls="--", color="#2a78d6", lw=1)
    ax1.axhline(100 * DIFERENCIA_ESTRATOS_MAX, ls="--", color="#eb6834", lw=1)
    ax1.set_xlabel("Umbral del pSQI (5-15 / 5-40 Hz)")
    ax1.set_ylabel("Puntos porcentuales")
    ax1.set_title(
        "Barrido del umbral del pSQI (líneas punteadas: 25 % global, 10 puntos)",
        fontsize=10,
        loc="left",
    )
    ax1.legend(fontsize=8)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta


def auditar(muestra: Path, out: Path, fs: float = FS) -> dict[str, Any]:
    from src.reports.generate_visualizations import plot_psd_comparison
    from src.reports.pulsedb_dqr_analysis import filtrar_para_psd

    emp = emparejar(muestra, fs)
    if emp.tabla.empty:
        raise RuntimeError(
            "No se pudo emparejar ninguna ventana de ventanas_npy con el CSV."
        )
    idx = calcular_indices(emp.senales, fs)
    th = SQIThresholds()
    ant = umbrales_anteriores()
    clase_guardada = (emp.tabla["clase_guardada"] == "rechazadas").to_numpy(int)

    flags_recalc = bandera(
        idx, "psqi_anterior", ant.psqi_min, ant.bsqi_min, ant.ksqi_min
    )
    reproduce = float((flags_recalc == clase_guardada).mean())
    rejilla = reproduccion_umbrales(idx, clase_guardada)

    anterior = resumir_configuracion(
        "decision_guardada",
        clase_guardada,
        emp.tabla,
        criterios_guardados(emp.tabla),
        {"columna": "csv", "umbral": None},
    )

    def _nueva(u: float) -> tuple[dict[str, Any], np.ndarray]:
        f = bandera(idx, "psqi_nuevo", u, th.bsqi_min, th.ksqi_min)
        res = resumir_configuracion(
            f"nueva_umbral_{u:.2f}",
            f,
            emp.tabla,
            criterios_recalculados(f, idx, "psqi_nuevo", u, th.bsqi_min, th.ksqi_min),
            {"columna": "psqi_nuevo", "umbral": u},
        )
        return res, f

    nueva, flags_nueva = _nueva(th.psqi_min)
    barrido = [_nueva(u)[0] for u in BARRIDO_PSQI]
    sugerido = max((b["psqi"]["umbral"] for b in barrido if b["cumple"]), default=None)

    resumen: dict[str, Any] = {
        "ventanas_emparejadas": len(emp.tabla),
        "sujetos": int(emp.tabla["subject_id"].nunique()),
        "grupos_descartados": emp.descartes,
        "reproduccion_compuerta_anterior": round(reproduce, 4),
        "reproduccion_umbrales": rejilla[:5],
        "criterios": {
            "rechazo_global_max": RECHAZO_GLOBAL_MAX,
            "cociente_estratos_pas_max": COCIENTE_ESTRATOS_MAX,
            "diferencia_estratos_pas_max": DIFERENCIA_ESTRATOS_MAX,
            "regla": "global <= 25 % y (cociente PAS <= 1.25 o diferencia <= 10 pp)",
            "n_min_ventanas_por_estrato": N_MIN_ESTRATO,
            "n_min_sujetos_por_estrato": N_MIN_SUJETOS,
        },
        "anterior": anterior,
        "nueva": nueva,
        "barrido_psqi": barrido,
        "umbral_psqi_sugerido": sugerido,
        "nota": (
            "Tasas ponderadas a la muestra completa a partir de <= 8 ventanas por "
            "sujeto: es una estimación. La cifra definitiva sale al rehacer la "
            "muestra (B3) con la compuerta nueva."
        ),
    }

    out.mkdir(parents=True, exist_ok=True)
    detalle = pd.concat([emp.tabla.reset_index(drop=True), idx], axis=1)
    detalle["flag_guardado"] = clase_guardada
    detalle["flag_nuevo"] = flags_nueva
    detalle.to_csv(out / "ventanas_auditadas.csv", index=False)
    (out / "auditoria_compuerta.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    (out / "auditoria_compuerta.md").write_text(_markdown(resumen), encoding="utf-8")
    figura_estratos(anterior, nueva, out / "rechazo_por_estrato_compuerta.png")
    figura_barrido(barrido, out / "barrido_umbral_psqi.png")
    acept, rech = emp.senales[flags_nueva == 0], emp.senales[flags_nueva == 1]
    if len(acept) and len(rech):
        plot_psd_comparison(
            filtrar_para_psd(acept, fs),
            filtrar_para_psd(rech, fs),
            fs,
            out,
            mains_hz=60.0,
            stem="psd_compuerta_nueva",
        )
    return resumen


def _markdown(r: dict[str, Any]) -> str:
    cabecera = (
        f"Ventanas emparejadas: {r['ventanas_emparejadas']} de {r['sujetos']} "
        f"sujetos. Reproducción con los umbrales anteriores declarados: "
        f"{100 * r['reproduccion_compuerta_anterior']:.1f} %."
    )
    lineas = [
        "# Auditoría de la compuerta de calidad (Paso 1)",
        "",
        cabecera,
        "",
        (
            "| Estrato | Ventanas | Sujetos | Rechazo muestra | Rechazo nuevo | "
            "Rechazo nuevo por paciente |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for dim in ("por_estrato_pas", "por_edad"):
        for k, v in r["anterior"][dim].items():
            nv = r["nueva"][dim][k]
            lineas.append(
                f"| {k} | {v['n_ventanas']} | {v['n_sujetos']} | "
                f"{100 * v['rechazo']:.1f} % | {100 * nv['rechazo']:.1f} % | "
                f"{100 * nv['rechazo_por_paciente']:.1f} % |"
            )
    lineas += [
        "",
        "## Barrido del umbral del pSQI (5-40 Hz)",
        "",
        "| Umbral | Rechazo global | Cociente PAS | Diferencia PAS (pp) | Cumple |",
        "|---|---|---|---|---|",
    ]
    for b in r["barrido_psqi"]:
        lineas.append(
            f"| {b['psqi']['umbral']:.2f} | {100 * b['rechazo_global']:.1f} % | "
            f"{b['cociente_estratos_pas']} | {b['diferencia_estratos_pas_pp']} | "
            f"{'sí' if b['cumple'] else 'no'} |"
        )
    lineas += [
        "",
        f"Regla: {r['criterios']['regla']}.",
        f"Umbral sugerido: {r['umbral_psqi_sugerido']}",
        "",
        r["nota"],
    ]
    return "\n".join(lineas) + "\n"


def _imprimir(r: dict[str, Any], out: Path) -> None:
    print(
        f"[auditoría] {r['ventanas_emparejadas']} ventanas de {r['sujetos']} sujetos "
        f"· {len(r['grupos_descartados'])} grupo(s) descartado(s)"
    )
    for d in r["grupos_descartados"]:
        print(f"    descartado: {d['sujeto']} {d['clase']} ({d['motivo']})")
    print(
        "[control] reproducción con los umbrales anteriores declarados: "
        f"{100 * r['reproduccion_compuerta_anterior']:.1f} %"
    )
    for f in r["reproduccion_umbrales"][:3]:
        print(
            f"    pSQI(1-40)>={f['psqi_min']:.2f} bSQI>={f['bsqi_min']:.2f} "
            f"kSQI>={f['ksqi_min']:.1f} -> coincide {100 * f['coincidencia']:.1f} %"
        )
    for nombre, etiqueta in (("anterior", "muestra"), ("nueva", "nueva")):
        x = r[nombre]
        print(
            f"[{etiqueta:7s}] rechazo global {100 * x['rechazo_global']:5.1f} % · "
            f"cociente PAS {x['cociente_estratos_pas']} · diferencia PAS "
            f"{x['diferencia_estratos_pas_pp']} pp · motivos "
            f"{x['rechazos_por_criterio']} · cumple {x['cumple']}"
        )
        for dim in ("por_estrato_pas", "por_edad"):
            for k, v in x[dim].items():
                print(
                    f"    {k:8s} {v['n_ventanas']:3d} ventanas · {v['n_sujetos']:2d} "
                    f"sujetos · rechazo {100 * v['rechazo']:5.1f} % · por paciente "
                    f"{100 * v['rechazo_por_paciente']:5.1f} %"
                )
    print("[barrido] umbral · global · dif. PAS (pp) · cumple")
    for b in r["barrido_psqi"]:
        print(
            f"    {b['psqi']['umbral']:.2f} · {100 * b['rechazo_global']:5.1f} % · "
            f"{b['diferencia_estratos_pas_pp']} · {b['cumple']}"
        )
    print(
        f"[regla] {r['criterios']['regla']} · umbral sugerido: "
        f"{r['umbral_psqi_sugerido']}"
    )
    print(f"[auditoría] resultados en {out}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Paso 1: auditoría de la compuerta RF4")
    p.add_argument(
        "--muestra", type=Path, default=Path("data/processed/pulsedb_muestra")
    )
    p.add_argument(
        "--out", type=Path, default=Path("figures/pulsedb/auditoria_compuerta")
    )
    args = p.parse_args(argv)
    _imprimir(auditar(args.muestra, args.out), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
