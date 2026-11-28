from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from src.evaluation.registro import sha256_archivo
from src.fase5.config_fase5 import (
    ERROR,
    GUARDA,
    OK,
    ORDEN_DECISION,
    TECHO_REGULATORIO,
    ConfigFase5,
    EntradaFaltanteError,
    cargar_json,
    cargar_parametros_congelados,
    escribir_json_atomico,
)

PLANTILLA_APROBACION: dict[str, Any] = {
    "hash_evidencia": "<copiar de decision_go_no_go.json>",
    "decision_aprobada": "NO_GO | GO_CONDICIONAL | GO",
    "aprobado_por": [
        {"nombre": "", "rol": "validación clínica"},
        {"nombre": "", "rol": "ingeniería TI"},
        {"nombre": "", "rol": "ética, privacidad y calidad"},
    ],
    "fecha": "",
    "observaciones": "",
}
ROLES_FIRMA: tuple[str, ...] = ("validación clínica", "ingeniería TI", "ética, privacidad y calidad")


class ReglasInvalidasError(ValueError):
    pass


def leer_reglas(ruta: Path, criterios_semaforo: dict[str, Any]) -> dict[str, Any]:
    ruta = Path(ruta)
    if not ruta.exists():
        raise EntradaFaltanteError(f"No existe {ruta} (reglas del go/no-go).")
    reglas = json.loads(ruta.read_text(encoding="utf-8"))
    faltan = [
        k
        for k in reglas.get("bloqueantes", []) + reglas.get("no_bloqueantes", [])
        if k not in criterios_semaforo
    ]
    if faltan:
        raise ReglasInvalidasError(
            f"Las reglas citan criterios que no existen en resumen_fase4.json: {faltan}. "
            f"Disponibles: {sorted(criterios_semaforo)}"
        )
    reglas.setdefault("criterios_fase5", {})
    reglas.setdefault("pendiente_bloqueante_es_no_go", True)
    return reglas


def _color_min(valor: float | None, verde: float, amarillo: float) -> str:
    if valor is None:
        return "pendiente"
    return "verde" if valor >= verde else "amarillo" if valor >= amarillo else "rojo"


def _color_max(valor: float | None, verde_max: float, amarillo_max: float) -> str:
    if valor is None:
        return "pendiente"
    return "verde" if valor <= verde_max else "amarillo" if valor <= amarillo_max else "rojo"


def evaluar_criterios_fase5(
    reglas_f5: dict[str, Any], est: dict[str, Any], cla: dict[str, Any], cfg: ConfigFase5
) -> list[dict[str, Any]]:
    filas = []
    test_cla = (cla.get("conjuntos") or {}).get("test")
    tres = test_cla.get("tres_clases") if isinstance(test_cla, dict) else None
    test_est = (est.get("conjuntos") or {}).get("test")
    for clave, r in reglas_f5.items():
        valor: Any = None
        if clave == "test_evaluado":
            cert = cargar_json(cfg.fase4.test_final)
            if cert is None:
                color = "pendiente"
            else:
                valor = not cert.get("reevaluacion_forzada", False)
                color = "verde" if valor else "rojo"
        elif clave == "kappa_3clases_test":
            valor = tres.get("kappa_cuadratico") if tres else None
            color = _color_min(valor, r.get("verde", 0.6), r.get("amarillo", 0.4))
        elif clave == "tasa_cruce_grave_test":
            valor = tres.get("tasa_cruce_grave") if tres else None
            color = _color_max(valor, r.get("verde_max", 0.02), r.get("amarillo_max", 0.05))
        elif clave == "estratos_problema_test":
            if isinstance(test_est, dict):
                valor = sum(1 for e in est.get("estratos_problema", []) if e.get("conjunto") == "test")
            color = _color_max(valor, r.get("verde_max", 0), r.get("amarillo_max", 1))
        elif clave == "discrepancia_parametros":
            try:
                valor = bool(cargar_parametros_congelados(cfg).get("discrepancia_parametros"))
                color = "rojo" if valor else "verde"
            except EntradaFaltanteError:
                color = "pendiente"
        else:
            color = "pendiente"
            valor = f"criterio desconocido: {clave}"
        filas.append(
            {
                "criterio": clave,
                "color": color,
                "valor": valor,
                "bloqueante": bool(r.get("bloqueante", False)),
                "fuente": "fase5",
                "regla": r.get("regla") or {k: v for k, v in r.items() if k != "bloqueante"},
            }
        )
    return filas


def decidir(filas: list[dict[str, Any]], pendiente_es_no_go: bool) -> str:
    bloq = [f for f in filas if f["bloqueante"]]
    if any(f["color"] == "rojo" for f in bloq):
        return "NO_GO"
    if pendiente_es_no_go and any(f["color"] == "pendiente" for f in bloq):
        return "NO_GO"
    if any(f["color"] in ("rojo", "amarillo") for f in filas if not f["bloqueante"]):
        return "GO_CONDICIONAL"
    if any(f["color"] == "amarillo" for f in bloq):
        return "GO_CONDICIONAL"
    return "GO"


def motivos(filas: list[dict[str, Any]], decision: str) -> list[str]:
    out = []
    for f in filas:
        if f["color"] == "verde":
            continue
        tipo = "BLOQUEANTE" if f["bloqueante"] else "no bloqueante"
        out.append(f"{f['criterio']} ({tipo}) en {f['color']} (valor: {f['valor']})")
    if not out:
        out.append("Todos los criterios en verde.")
    out.append(f"Decisión propuesta: {decision}. Techo regulatorio: {TECHO_REGULATORIO}.")
    return out


def archivos_evidencia(cfg: ConfigFase5) -> list[Path]:
    from src.serving.empaquetar import ultima_version

    v = ultima_version(cfg.fase4.modelos_dir)
    return [
        cfg.resumen_fase4,
        cfg.fase4.out_dir / "riesgos.json",
        cfg.out_dir / "estratificacion.json",
        cfg.out_dir / "clasificacion.json",
        cfg.fase4.test_final,
        (cfg.fase4.modelos_dir / v / "manifiesto.json") if v else cfg.fase4.modelos_dir / "_sin_artefacto_",
    ]


def hash_evidencia(evidencia: dict[str, str], reglas: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps({"evidencia": evidencia, "reglas": reglas}, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def proponer_decision(cfg: ConfigFase5) -> dict[str, Any]:
    sem = cargar_json(cfg.resumen_fase4)
    if not sem:
        raise EntradaFaltanteError(f"No existe {cfg.resumen_fase4}: corra antes --fase 4.")
    est = cargar_json(cfg.out_dir / "estratificacion.json") or {}
    cla = cargar_json(cfg.out_dir / "clasificacion.json") or {}
    reglas = leer_reglas(cfg.reglas, sem.get("criterios", {}))
    filas = []
    for clave in reglas["bloqueantes"] + reglas["no_bloqueantes"]:
        c = sem["criterios"][clave]
        filas.append(
            {
                "criterio": clave,
                "color": c.get("color", "pendiente"),
                "valor": c.get("valor"),
                "bloqueante": clave in reglas["bloqueantes"],
                "fuente": "fase4",
                "regla": c.get("regla"),
            }
        )
    filas += evaluar_criterios_fase5(reglas["criterios_fase5"], est, cla, cfg)
    decision = decidir(filas, bool(reglas["pendiente_bloqueante_es_no_go"]))
    evidencia = {
        p.name if p.name != "manifiesto.json" else "manifiesto.json": sha256_archivo(p)
        for p in archivos_evidencia(cfg)
        if p.is_file()
    }
    return {
        "decision_propuesta": decision,
        "criterios": filas,
        "motivos": motivos(filas, decision),
        "hash_evidencia": hash_evidencia(evidencia, reglas),
        "archivos_evidencia": evidencia,
        "version_reglas": reglas.get("version_reglas"),
        "estado": "PROPUESTA",
        "techo_regulatorio": TECHO_REGULATORIO,
    }


def crear_plantilla_aprobacion(ruta: Path) -> bool:
    ruta = Path(ruta)
    if ruta.exists():
        return False
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(PLANTILLA_APROBACION, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


def verificar_aprobacion(cfg: ConfigFase5, propuesta: dict[str, Any]) -> dict[str, Any]:
    aprob = cargar_json(cfg.aprobacion)
    if aprob is None:
        return {"estado": "PROPUESTA", "motivo": "no hay archivo de aprobación"}
    if aprob.get("hash_evidencia") != propuesta["hash_evidencia"]:
        return {"estado": "PROPUESTA", "motivo": "la firma no cita el hash de evidencia vigente"}
    firmas = aprob.get("aprobado_por") or []
    nombres = {str(f.get("rol", "")).strip(): str(f.get("nombre", "")).strip() for f in firmas}
    faltan = [r for r in ROLES_FIRMA if not nombres.get(r)]
    if faltan:
        return {"estado": "PROPUESTA", "motivo": f"faltan firmas: {faltan}"}
    if not str(aprob.get("fecha", "")).strip():
        return {"estado": "PROPUESTA", "motivo": "falta la fecha de la firma"}
    aprobada = aprob.get("decision_aprobada")
    if aprobada not in ORDEN_DECISION:
        return {"estado": "PROPUESTA", "motivo": f"decision_aprobada inválida: {aprobada!r}"}
    if ORDEN_DECISION[aprobada] > ORDEN_DECISION[propuesta["decision_propuesta"]]:
        return {
            "estado": "RECHAZADO_FIRMA_INVALIDA",
            "motivo": (
                f"la firma ({aprobada}) es menos restrictiva que la propuesta "
                f"({propuesta['decision_propuesta']}): un humano puede bajar la decisión, nunca subirla"
            ),
        }
    return {
        "estado": "DECIDIDO",
        "decision_final": aprobada,
        "firmantes": [{"rol": r, "nombre": nombres[r]} for r in ROLES_FIRMA],
        "fecha": aprob["fecha"],
        "observaciones": aprob.get("observaciones", ""),
    }


def escribir_md(dec: dict[str, Any], ruta: Path) -> Path:
    from src.fase5.config_fase5 import DECLARACION_REGULATORIA

    lineas = [
        "# Decisión go/no-go — Fase 5 AASIM",
        "",
        f"> {DECLARACION_REGULATORIA}",
        "",
        f"- **Decisión propuesta:** {dec['decision_propuesta']}",
        f"- **Estado:** {dec['estado']}" + (f" ({dec.get('motivo_estado')})" if dec.get("motivo_estado") else ""),
        f"- **Decisión final:** {dec.get('decision_final', '—')}",
        f"- **Hash de evidencia:** `{dec['hash_evidencia']}`",
        f"- **Techo regulatorio:** {dec['techo_regulatorio']}",
        "",
        "| Criterio | Fuente | Bloqueante | Color | Valor |",
        "|---|---|---|---|---|",
    ]
    for f in dec["criterios"]:
        lineas.append(
            f"| {f['criterio']} | {f['fuente']} | {'sí' if f['bloqueante'] else 'no'} | {f['color']} | {f['valor']} |"
        )
    lineas += ["", "## Motivos", *[f"- {m}" for m in dec["motivos"]], ""]
    lineas += [
        "## Cómo firmar",
        "Copie el hash de evidencia en `config/aprobacion_fase5.json`, complete los tres",
        "nombres, la fecha y la decisión aprobada (igual o más restrictiva que la propuesta)",
        "y vuelva a correr `--fase 5 --pasos go_no_go`. Si la evidencia cambia, el hash",
        "cambia y hay que volver a firmar.",
    ]
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta


def ejecutar(cfg: ConfigFase5) -> dict[str, Any]:
    cfg.preparar()
    propuesta = proponer_decision(cfg)
    crear_plantilla_aprobacion(cfg.aprobacion)
    ver = verificar_aprobacion(cfg, propuesta)
    dec = {**propuesta, "estado": ver["estado"], "motivo_estado": ver.get("motivo")}
    for k in ("decision_final", "firmantes", "fecha", "observaciones"):
        if k in ver:
            dec[k] = ver[k]
    return dec


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso
    from src.fase5.tablas_latex_f5 import tabla_go_no_go

    argparse.ArgumentParser(description="Fase 5 - Paso 3: decisión go/no-go").parse_args(argv)
    cfg = ConfigFase5()
    try:
        dec = ejecutar(cfg)
    except (EntradaFaltanteError, ReglasInvalidasError) as exc:
        print(f"ERROR: {exc}")
        return ERROR
    ruta = escribir_json_atomico(cfg.decision, dec)
    md = escribir_md(dec, cfg.out_dir / "decision_go_no_go.md")
    tabla = tabla_go_no_go(cfg)
    registrar_paso(
        cfg.fase4,
        "go_no_go",
        {"decision_" + dec["decision_propuesta"]: 1.0},
        {"estado": dec["estado"], "hash_evidencia": dec["hash_evidencia"]},
        [ruta, md, tabla],
        fase=5,
    )
    print(f"[go_no_go] propuesta {dec['decision_propuesta']} · estado {dec['estado']}")
    if dec["estado"] == "RECHAZADO_FIRMA_INVALIDA":
        print(f"ERROR de firma: {dec['motivo_estado']}")
        return GUARDA
    return OK


if __name__ == "__main__":
    sys.exit(main())
