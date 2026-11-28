from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.fase5.config_fase5 import (
    DECLARACION_REGULATORIA,
    ERROR,
    OK,
    ConfigFase5,
    cargar_json,
    escribir_json_atomico,
    exigir_decision,
)

RESPONSABLE_POR_CATEGORIA: dict[str, str] = {
    "Clínico": "Buitrago",
    "Desempeño por subgrupo": "Buitrago",
    "Error crítico de categoría": "Buitrago",
    "Robustez": "Rocha",
    "Dominio": "Rocha",
    "Seguridad": "Rocha",
    "Ingeniería": "Rocha",
    "Privacidad": "Hidalgo",
    "Equidad": "Hidalgo",
    "Regulatorio": "Hidalgo",
}
TIPO_POR_CATEGORIA: dict[str, str] = {
    "Clínico": "tecnica",
    "Robustez": "monitoreo",
    "Dominio": "monitoreo",
    "Seguridad": "tecnica",
    "Ingeniería": "tecnica",
    "Privacidad": "documental",
    "Equidad": "datos",
    "Regulatorio": "documental",
}
VERIFICACION_POR_CATEGORIA: dict[str, tuple[str, float | None]] = {
    "Regulatorio": ("fracción de salidas con la declaración regulatoria = 1", 1.0),
    "Clínico": ("sensibilidad HTA >= 140 por paciente en sandbox >=", 0.80),
    "Robustez": ("tasa de rechazo por lote en sandbox <=", 0.30),
    "Dominio": ("features con PSI > 0.25 por lote en sandbox <", 3.0),
    "Privacidad": ("IDs originales encontrados por escanear_ids =", 0.0),
    "Seguridad": ("cargas con IntegridadError del artefacto en sandbox =", 0.0),
    "Ingeniería": ("diferencia de predicción extremo a extremo vs features <=", 1e-6),
    "Equidad": ("cociente de disparidad del MAE por paciente <=", 1.25),
}
PLAZO_POR_TIPO: dict[str, str] = {
    "restriccion_uso": "antes del sandbox",
    "tecnica": "antes del sandbox",
    "documental": "antes del sandbox",
    "monitoreo": "durante el sandbox",
    "datos": "antes de reentrenar",
}


@dataclass
class AccionMitigacion:
    id: str
    riesgo: str
    origen: str
    tipo: str
    accion: str
    responsable: str
    plazo: str
    metrica_verificacion: str
    umbral_verificacion: float | None
    estado: str = "abierta"


_RANGOS_EDAD = {"<40": [None, 40], "40-60": [40, 60], "60-75": [60, 75], ">=75": [75, None]}
_RANGOS_FC = {"<60": [None, 60], "60-100": [60, 100], ">=100": [100, None]}
_FUENTES = {"VitalDB (quirófano)": "VitalDB", "MIMIC (UCI)": "MIMIC"}
_NOTA_POR_VENTANA = "aproximación: estrato por mediana del paciente, restricción aplicada por ventana"


def _condicion(variable: str, estrato: str, cortes_calidad: list | None) -> dict[str, Any] | None:
    estrato = estrato.strip()
    if variable == "fuente":
        return {"campo": "source", "valor": _FUENTES.get(estrato, estrato)}
    if variable == "sexo":
        return {"campo": "biological_sex", "valor": estrato}
    if variable == "edad" and estrato in _RANGOS_EDAD:
        return {"campo": "age", "rango": _RANGOS_EDAD[estrato]}
    if variable == "frecuencia_cardiaca" and estrato in _RANGOS_FC:
        return {"campo": "feat_ecg_picos_lpm", "rango": _RANGOS_FC[estrato], "nota": _NOTA_POR_VENTANA}
    if variable == "calidad_senal" and cortes_calidad and estrato[:2] in ("T1", "T2", "T3"):
        i = int(estrato[1]) - 1
        return {
            "campo": "sqi_composite",
            "rango": [cortes_calidad[i], cortes_calidad[i + 1]],
            "nota": _NOTA_POR_VENTANA,
        }
    return None


def restriccion_para(problema: dict[str, Any], motivo: str, cortes_calidad: list | None) -> dict[str, Any] | None:
    var, est = problema["variable"], str(problema["estrato"])
    if "×" in var:
        partes_var = var.split("×")
        partes_est = [e.strip() for e in est.split("|")]
        conds = [_condicion(v, e, cortes_calidad) for v, e in zip(partes_var, partes_est, strict=False)]
        if any(c is None for c in conds) or not conds:
            return None
        return {"condiciones": conds, "efecto": "advertencia", "motivo": motivo}
    c = _condicion(var, est, cortes_calidad)
    return None if c is None else {**c, "efecto": "advertencia", "motivo": motivo}


def construir_plan(
    riesgos: dict[str, Any] | None,
    est: dict[str, Any] | None,
    cla: dict[str, Any] | None,
    dec: dict[str, Any] | None,
) -> tuple[list[AccionMitigacion], list[dict[str, Any]]]:
    acciones: list[AccionMitigacion] = []
    restricciones: list[dict[str, Any]] = []

    def _nueva(**kw: Any) -> AccionMitigacion:
        a = AccionMitigacion(id=f"MIT-{len(acciones) + 1:02d}", **kw)
        acciones.append(a)
        return a

    for r in (riesgos or {}).get("matriz_riesgos", []):
        cat = r.get("categoria", "")
        tipo = TIPO_POR_CATEGORIA.get(cat, "tecnica")
        metrica, umbral = VERIFICACION_POR_CATEGORIA.get(cat, ("criterio verificado en la próxima revisión =", 1.0))
        _nueva(
            riesgo=r["riesgo"],
            origen="fase4.matriz",
            tipo=tipo,
            accion=r.get("mitigacion") or "definir mitigación",
            responsable=RESPONSABLE_POR_CATEGORIA.get(cat, "Rocha"),
            plazo=PLAZO_POR_TIPO[tipo],
            metrica_verificacion=f"{metrica} {umbral}" if umbral is not None else metrica,
            umbral_verificacion=umbral,
        )

    cortes_cal = ((est or {}).get("variables_tecnicas") or {}).get("cortes_calidad_dev")
    for prob in (est or {}).get("estratos_problema", []):
        mae = prob.get("mae")
        a = _nueva(
            riesgo=f"Desempeño por subgrupo: {prob['variable']} = {prob['estrato']} ({prob['conjunto']})",
            origen="fase5.estrato",
            tipo="restriccion_uso",
            accion=(
                f"Advertir las predicciones de {prob['variable']} = {prob['estrato']} y vigilar su MAE "
                f"(peor que el resto en {prob['dif_vs_resto']:.1f} mmHg, p Holm {prob['p_holm']:.3f})"
            ),
            responsable="Buitrago",
            plazo="antes del sandbox",
            metrica_verificacion=(
                f"MAE por paciente del estrato en sandbox <= 1.25 x MAE global "
                f"(hoy {mae:.1f} mmHg)" if isinstance(mae, int | float) else "MAE del estrato <= 1.25 x global"
            ),
            umbral_verificacion=1.25,
        )
        rest = restriccion_para(prob, a.id, cortes_cal)
        if rest is not None:
            restricciones.append(rest)
        else:
            a.accion += ". No es aplicable automáticamente en inferencia (depende de la PAS real): se vigila en monitoreo."

    conj = (cla or {}).get("conjuntos") or {}
    base = conj.get("test") if isinstance(conj.get("test"), dict) else conj.get("dev")
    if isinstance(base, dict):
        tasa = (base.get("tres_clases") or {}).get("tasa_cruce_grave")
        if tasa:
            _nueva(
                riesgo=f"Error crítico de categoría (cruce grave en {tasa:.1%} de los pacientes)",
                origen="fase5.clasificacion",
                tipo="tecnica",
                accion="Toda predicción 'normotenso' o 'hipertensa' se confirma con manguito; revisar casos en la galería",
                responsable="Buitrago",
                plazo="antes del sandbox",
                metrica_verificacion="tasa de cruce grave por paciente <= 0.02",
                umbral_verificacion=0.02,
            )

    for f in (dec or {}).get("criterios", []):
        if f.get("color") not in ("rojo", "amarillo"):
            continue
        _nueva(
            riesgo=f"Criterio {f['criterio']} en {f['color']}",
            origen="fase5.go_no_go",
            tipo="documental" if f["criterio"] in ("privacidad_ids", "test_evaluado") else "tecnica",
            accion=f"Llevar {f['criterio']} a verde (valor actual: {f.get('valor')})",
            responsable="Hidalgo" if "privacidad" in f["criterio"] or "disparidad" in f["criterio"] else "Rocha",
            plazo="antes del sandbox" if f.get("bloqueante") else "durante el sandbox",
            metrica_verificacion=f"criterio {f['criterio']} en verde en la próxima evaluación",
            umbral_verificacion=None,
        )
    return acciones, restricciones


def escribir_md(acciones: list[AccionMitigacion], restricciones: list[dict[str, Any]], ruta: Path) -> Path:
    lineas = ["# Plan de mitigación — Fase 5 AASIM", "", f"> {DECLARACION_REGULATORIA}", ""]
    for plazo in ("antes del sandbox", "durante el sandbox", "antes de reentrenar"):
        grupo = [a for a in acciones if a.plazo == plazo]
        if not grupo:
            continue
        lineas += [f"## {plazo.capitalize()}", "", "| Id | Riesgo | Tipo | Acción | Responsable | Verificación | Estado |",
                   "|---|---|---|---|---|---|---|"]
        lineas += [
            f"| {a.id} | {a.riesgo} | {a.tipo} | {a.accion} | {a.responsable} | {a.metrica_verificacion} | {a.estado} |"
            for a in grupo
        ]
        lineas.append("")
    lineas += ["## Restricciones de uso", ""]
    lineas += [f"- `{r}`" for r in restricciones] or ["- Ninguna."]
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta


def crear_version_con_restricciones(cfg: ConfigFase5, restricciones: list[dict[str, Any]]) -> Path | None:
    import json

    from src.evaluation.config_fase4 import cargar_abt_fase4
    from src.serving.empaquetar import empaquetar, ultima_version
    from src.serving.inferencia import ModeloAASIM

    v = ultima_version(cfg.fase4.modelos_dir)
    if v is None:
        return None
    d = cfg.fase4.modelos_dir / v
    modelo = ModeloAASIM.cargar(d)
    abt = cargar_abt_fase4(cfg.fase4)
    train = abt[abt["split"] == "train"].reset_index(drop=True)
    may, men, par = (int(x) for x in v.split("."))
    ref_ruta = d / "referencia_drift.json"
    man = modelo.manifiesto
    return empaquetar(
        cfg.fase4.modelos_dir,
        modelo.artefacto,
        train,
        modelo.parametros,
        version=f"{may}.{men}.{par + 1}",
        metricas_oof=man.get("metricas_oof"),
        metricas_test=man.get("metricas_test"),
        hash_datos=man.get("hash_datos", ""),
        referencia_drift=json.loads(ref_ruta.read_text(encoding="utf-8")) if ref_ruta.is_file() else None,
        origen_modelo=f"{man.get('origen_modelo', '')} · parche Fase 5 (restricciones de uso)",
        extra_manifiesto={"origen_seleccion": man.get("origen_seleccion"), "parche_de": v},
        extra_archivos={
            "restricciones_uso.json": {
                "declaracion_regulatoria": DECLARACION_REGULATORIA,
                "restricciones": restricciones,
            }
        },
    )


def _restricciones_vigentes(cfg: ConfigFase5) -> list[dict[str, Any]] | None:
    from src.serving.empaquetar import ultima_version

    v = ultima_version(cfg.fase4.modelos_dir)
    if v is None:
        return None
    r = cargar_json(cfg.fase4.modelos_dir / v / "restricciones_uso.json")
    return None if r is None else r.get("restricciones", [])


def ejecutar(cfg: ConfigFase5, crear_version: bool = True) -> dict[str, Any]:
    cfg.preparar()
    riesgos = cargar_json(cfg.fase4.out_dir / "riesgos.json")
    est = cargar_json(cfg.out_dir / "estratificacion.json")
    cla = cargar_json(cfg.out_dir / "clasificacion.json")
    dec = cargar_json(cfg.decision)
    acciones, restricciones = construir_plan(riesgos, est, cla, dec)
    out: dict[str, Any] = {
        "decision": (dec or {}).get("decision_final") or (dec or {}).get("decision_propuesta", "pendiente"),
        "estado_decision": (dec or {}).get("estado", "pendiente"),
        "acciones": [asdict(a) for a in acciones],
        "restricciones": restricciones,
        "version_con_restricciones": None,
    }
    permitido, motivo, d = exigir_decision(cfg, "GO_CONDICIONAL")
    es_condicional = permitido and d.get("decision_final") == "GO_CONDICIONAL"
    if crear_version and es_condicional and restricciones:
        if _restricciones_vigentes(cfg) == restricciones:
            out["nota_version"] = "La última versión ya trae estas restricciones: no se crea otra."
        else:
            nueva = crear_version_con_restricciones(cfg, restricciones)
            out["version_con_restricciones"] = nueva.name if nueva else None
            out["nota_version"] = (
                "Versión nueva creada: su manifiesto cambia la evidencia; vuelva a correr el "
                "go/no-go y a firmar. Las corridas siguientes no crean otra versión."
            )
    else:
        out["nota_version"] = (
            "No se crea versión nueva: requiere GO_CONDICIONAL firmado y al menos una restricción "
            f"({motivo})."
        )
    return out


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso
    from src.fase5.tablas_latex_f5 import tabla_mitigacion

    argparse.ArgumentParser(description="Fase 5 - Paso 4: plan de mitigación").parse_args(argv)
    cfg = ConfigFase5()
    if not (cfg.fase4.out_dir / "riesgos.json").exists():
        print("ERROR: falta riesgos.json: corra antes --fase 4 --pasos riesgos")
        return ERROR
    res = ejecutar(cfg)
    ruta = escribir_json_atomico(cfg.out_dir / "plan_mitigacion.json", res)
    rest = escribir_json_atomico(cfg.out_dir / "restricciones_uso.json", {"restricciones": res["restricciones"]})
    acciones = [AccionMitigacion(**a) for a in res["acciones"]]
    md = escribir_md(acciones, res["restricciones"], cfg.out_dir / "plan_mitigacion.md")
    tabla = tabla_mitigacion(cfg)
    registrar_paso(
        cfg.fase4,
        "mitigacion",
        {"n_acciones": len(res["acciones"]), "n_restricciones": len(res["restricciones"])},
        {"version_con_restricciones": res["version_con_restricciones"]},
        [ruta, rest, md, tabla],
        fase=5,
    )
    print(f"[mitigacion] {len(res['acciones'])} acciones · {len(res['restricciones'])} restricciones")
    return OK


if __name__ == "__main__":
    sys.exit(main())
