from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

RAIZ = Path(__file__).resolve().parents[2]
FASE3 = RAIZ / "results" / "modeling" / "fase3"
FASE3_V2 = RAIZ / "results" / "modeling" / "fase3_v2"
ABT_DIR = RAIZ / "data" / "processed" / "pulsedb_abt"

LIMITACIONES: tuple[str, ...] = (
    "Estimar la presión arterial a partir del PPG (y del ECG) es un problema mal "
    "condicionado: la forma y el tiempo de la onda de pulso dependen también del tono "
    "vascular, la rigidez arterial, la frecuencia cardíaca y el equipo, de modo que una "
    "misma señal es compatible con presiones distintas en personas distintas.",
    "Sin calibración por paciente, el modelo apenas mejora a la predicción de la media "
    "(MASE cercano a 1), en línea con lo publicado para evaluación por paciente: la "
    "mejora esperable es del 5-15 % y el 15 % es el techo del estado del arte.",
    "La PAT absoluta de PulseDB incluye un retardo del equipo (~0.55 s en MIMIC, "
    "~0.71 s en VitalDB) propio de cada paciente/monitor; solo su variación dentro del "
    "paciente tiene lectura fisiológica.",
    "La Sociedad Europea de Hipertensión (ESH) no recomienda los dispositivos de "
    "presión arterial sin manguito para el diagnóstico de hipertensión; su validación "
    "clínica sigue abierta.",
    "Por ello el uso propuesto de AASIM es de tamizaje y seguimiento CON calibración "
    "inicial con manguito, no de diagnóstico; los resultados son de prueba de concepto "
    "sobre datos de cuidados intensivos y quirófano (MIMIC, VitalDB).",
)


def _leer(ruta: Path) -> dict[str, Any] | None:
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def _f(v: Any, nd: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "sí" if v else "no"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}"
    return str(v)


def _pct(v: Any) -> str:
    return "-" if v is None else f"{100 * float(v):.1f} %"


def seccion_pat(diag: dict | None, manifiesto: dict | None) -> list[str]:
    out = ["## 1. Bug de la PAT", ""]
    out += [
        "La onda de pulso del PPG llega a la pinza ~550 ms (MIMIC) y ~710 ms (VitalDB) "
        "después de la onda R por un retardo del equipo, constante dentro del paciente. "
        "La búsqueda antigua (0.10-0.60 s tras la R) lo cortaba: la mayoría de las "
        "ventanas quedaban sin PAT y las demás emparejaban latidos equivocados (ρ con la "
        "PAS = +0.14, signo al revés). Corrección: pie del PPG (máxima pendiente en los "
        "0.4 s previos al pico), moda de los retardos R -> pie entre 0.30 y 1.20 s, "
        "emparejamiento 1 a 1 a +-60 ms de la moda y QC por ventana "
        "(>= 4 latidos y DE <= 30 ms -> `feat_pat_valida`).",
        "",
    ]
    if manifiesto:
        pat = manifiesto.get("pat", {})
        out += [
            "| Indicador (desarrollo) | Antes (v1.1.0) | Después (v1.2.0) |",
            "|---|---|---|",
            f"| Ventanas con PAT válida | {_pct(pat.get('fraccion_dev_con_pat_antes'))} | "
            f"{_pct(pat.get('fraccion_dev_pat_valida_despues'))} |",
            "",
        ]
    if diag is None:
        return out + ["*Pendiente:* `uv run python scripts/diagnostico_pat.py`", ""]
    out += [
        "| Fuente | Pacientes | % ventanas válidas | Retardo mediano (ms) | "
        "DE intra-paciente mediana (ms) | ρ PAT-PAS mediana | % pacientes ρ < 0 |",
        "|---|---|---|---|---|---|---|",
    ]
    for fuente, b in {**diag["por_fuente"], "Total": diag["global"]}.items():
        out.append(
            f"| {fuente} | {b['n_pacientes']} | {_pct(b['fraccion_ventanas_validas'])} | "
            f"{_f(b['mediana_retardo_ms'], 0)} | {_f(b['de_intra_paciente_mediana_ms'], 1)} | "
            f"{_f(b['rho_mediana'], 3)} | {_pct(b['fraccion_rho_negativa'])} |"
        )
    crit = diag.get("criterios_aceptacion", {})
    out += [
        "",
        "Criterios de aceptación: "
        + ", ".join(f"{k} = {_f(v)}" for k, v in crit.items())
        + f". Histogramas: {', '.join(diag.get('histogramas', [])) or '-'} "
        "(en `results/modeling/fase3/`).",
        "",
    ]
    return out


def seccion_variables(manifiesto: dict | None) -> list[str]:
    out = ["## 2. Variables eliminadas", ""]
    if manifiesto is None:
        return out + ["*Pendiente:* `uv run python -m src.modeling.regenerar_abt`", ""]
    elim = manifiesto.get("columnas_eliminadas", {})
    por_motivo: dict[str, list[str]] = {}
    for col, motivo in elim.items():
        clave = motivo.split(" (")[0] if motivo.startswith("ruido") else motivo
        por_motivo.setdefault(clave, []).append(col)
    out += [
        f"ABT v{manifiesto['version']}: {manifiesto.get('n_features', '?')} columnas "
        f"`feat_*` ({len(elim)} eliminadas). Mismas ventanas, pacientes y particiones que "
        "la v1.1.0 (verificado por `subject_id` + `win_index`).",
        "",
        "| Motivo | Columnas |",
        "|---|---|",
    ]
    for motivo, cols in por_motivo.items():
        lista = (
            f"{len(cols)} columnas (`{cols[0]}` ...)" if len(cols) > 4
            else ", ".join(f"`{c}`" for c in cols)
        )
        out.append(f"| {motivo} | {lista} |")
    red = manifiesto.get("pares_redundantes_dev_rho_ge_0_95", [])
    out += [
        "",
        "Parejas restantes con |ρ| >= 0.95: "
        + ("ninguna." if not red else "; ".join(f"{p['a']} ~ {p['b']}" for p in red)),
        "",
    ]
    return out


def seccion_escalera(antes: dict | None, despues: dict | None) -> list[str]:
    from src.modeling.escalera_modelos import tabla_antes_despues, tabla_criterios

    out = ["## 3. Escalera de modelos (sin calibración)", ""]
    if despues is None:
        return out + ["*Pendiente:* `uv run python -m src.modeling.escalera_modelos`", ""]
    out += [
        "Escalera v2: Dummy -> Ridge núcleo -> LightGBM regularizado (sin `2_lineal_pat` "
        "ni la red híbrida, que queda como anexo). Criterio: IC 95 % bootstrap por "
        "paciente de MAE_dummy - MAE_modelo > 0, brecha <= 30 %, AUC >= 0.65 con DE <= "
        "0.10.",
        "",
        tabla_criterios(despues),
        "",
    ]
    if antes is not None:
        out += ["### Antes / después", "", tabla_antes_despues(antes, despues), ""]
    return out


def seccion_calibrado(
    antes_v1: dict | None, antes_v2: dict | None, despues: dict | None
) -> list[str]:
    from src.modeling.modo_calibrado import tabla_calibrado_md

    out = ["## 4. Modo calibrado (línea principal)", ""]
    if antes_v1 is not None:
        r = antes_v1.get("regresion", {})
        m = antes_v1.get("modelo", {})
        out += [
            "Antes (v1.1.0, Ridge calibrado alpha = 100, todas las delta-features): "
            f"MAE {_f(r.get('mae_modelo'))} mmHg, ME ± DE {_f(r.get('sesgo_modelo'))} ± "
            f"{_f(r.get('sd_error_modelo'))}, AUC ventana "
            f"{_f(m.get('ventana', {}).get('auc'), 3)}, AUC paciente "
            f"{_f(m.get('paciente', {}).get('auc'), 3)}.",
            "",
        ]
    if despues is None:
        return out + ["*Pendiente:* `uv run python -m src.modeling.modo_calibrado`", ""]
    out += [
        f"Después (ABT {despues.get('abt_version', 'vigente')}; "
        f"`delta_feat_pat_pie_media_ms` presente: {_f(despues.get('delta_pat_pie_presente'))}):",
        "",
        tabla_calibrado_md(despues, antes_v2),
        "",
    ]
    abl = despues.get("ablacion_pat", {})
    if abl:
        out += ["Ablación de la PAT (aporte = MAE sin PAT - MAE con PAT):", ""]
        for tipo, a in abl.items():
            out.append(
                f"* {tipo}: MAE con PAT {_f(a['mae_con_pat'])} / sin PAT "
                f"{_f(a['mae_sin_pat'])} -> aporte {_f(a['aporte_pat_mmhg'])} mmHg; "
                f"AUC paciente {_f(a['auc_paciente_con_pat'], 3)} / "
                f"{_f(a['auc_paciente_sin_pat'], 3)}."
            )
        out.append("")
    dist = despues.get("error_por_distancia", [])
    if dist:
        claves = [k for k in dist[0] if k.startswith("mae_")]
        out += [
            "Decaimiento del error con la distancia a la calibración (primeras 10 ventanas):",
            "",
            "| Distancia | n | " + " | ".join(k[4:] for k in claves) + " |",
            "|---" * (len(claves) + 2) + "|",
        ]
        for d in dist[:10]:
            out.append(
                f"| {d['distancia']} | {d['n_ventanas']} | "
                + " | ".join(_f(d[k]) for k in claves)
                + " |"
            )
        out.append("")
    return out


def generar(out: Path = FASE3_V2 / "RESUMEN_CAMBIOS.md") -> Path:
    diag = _leer(FASE3 / "diagnostico_pat.json")
    manifiesto = _leer(ABT_DIR / "abt_manifest_v1.2.0.json")
    esc_antes = _leer(FASE3 / "escalera_modelos.json")
    esc_despues = _leer(FASE3_V2 / "escalera_modelos.json")
    cal_antes_v1 = _leer(FASE3 / "calibrado" / "metricas_hta_calibrado_val.json")
    cal_antes_v2 = _leer(FASE3_V2 / "calibrado" / "resumen_calibrado_v1.1.0.json")
    cal_despues = _leer(FASE3_V2 / "calibrado" / "resumen_calibrado.json")

    lineas = [
        "# Resumen de cambios - Fase 3 v2 (PAT corregida, ABT v1.2.0, escalera v2)",
        "",
        "Todo con datos de DESARROLLO (train + val). El test congelado no se ha tocado: "
        "se evaluará una sola vez, con el modelo ya elegido (regla R4).",
        "",
        *seccion_pat(diag, manifiesto),
        *seccion_variables(manifiesto),
        *seccion_escalera(esc_antes, esc_despues),
        *seccion_calibrado(cal_antes_v1, cal_antes_v2, cal_despues),
        "## 5. Frases para el informe (limitaciones)",
        "",
        *[f"* {t}" for t in LIMITACIONES],
        "",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lineas), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Genera RESUMEN_CAMBIOS.md (Tarea 6).")
    p.add_argument("--out", type=Path, default=FASE3_V2 / "RESUMEN_CAMBIOS.md")
    args = p.parse_args(argv)
    ruta = generar(args.out)
    print(f"[resumen_cambios] escrito en {ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
