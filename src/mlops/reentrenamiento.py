from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from src.fase5.config_fase5 import (
    NO_APLICA,
    OK,
    ConfigFase5,
    cargar_json,
    escribir_json_atomico,
    exigir_decision,
)

VARIABLES_DEMOGRAFICAS_POLITICA: tuple[str, ...] = ("sexo", "edad", "fuente")
EMPEORAMIENTO_MAX_MMHG: float = 2.0


def evaluar_disparadores(
    alertas: list[dict[str, Any]],
    fecha_manifiesto: str | None,
    n_pacientes_nuevos: int = 0,
    n_pacientes_train: int | None = None,
    umbrales: dict[str, Any] | None = None,
    ahora: datetime | None = None,
) -> dict[str, Any]:
    u = {"lotes_psi_sostenido": 3, "fraccion_datos_nuevos": 0.20, "dias_max_sin_revision": 180, **(umbrales or {})}
    ahora = ahora or datetime.now(UTC)
    disp: list[dict[str, Any]] = []
    if any(a.get("nivel") == "critico" for a in alertas):
        disp.append({"disparador": "alerta_critica", "detalle": "hay alertas de nivel crítico en el monitoreo"})
    lotes_psi = sorted({int(a["lote"]) for a in alertas if a.get("indicador") == "psi_entrada"
                        and a.get("nivel") == "alerta" and "lote" in a})
    racha = mejor = 0
    previo = None
    for lo in lotes_psi:
        racha = racha + 1 if previo is not None and lo == previo + 1 else 1
        mejor = max(mejor, racha)
        previo = lo
    if mejor >= u["lotes_psi_sostenido"]:
        disp.append({"disparador": "drift_sostenido", "detalle": f"PSI en alerta {mejor} lotes seguidos"})
    if n_pacientes_train and n_pacientes_nuevos >= u["fraccion_datos_nuevos"] * n_pacientes_train:
        disp.append({"disparador": "datos_nuevos",
                     "detalle": f"{n_pacientes_nuevos} pacientes nuevos (>= {u['fraccion_datos_nuevos']:.0%} de {n_pacientes_train})"})
    if fecha_manifiesto:
        f = datetime.fromisoformat(fecha_manifiesto)
        if f.tzinfo is None:
            f = f.replace(tzinfo=UTC)
        if ahora - f > timedelta(days=u["dias_max_sin_revision"]):
            disp.append({"disparador": "plazo_vencido", "detalle": f"más de {u['dias_max_sin_revision']} días sin revisión"})
    return {
        "disparadores": disp,
        "recomendacion": "reentrenar" if disp else "no_reentrenar",
        "requisitos": [
            "test nuevo nunca usado por ninguna versión anterior (R4)",
            "repetir la Fase 4 completa y el go/no-go de la Fase 5 con firma nueva",
            "versión MENOR (datos nuevos) o MAYOR (features nuevas), nunca PARCHE",
            "linaje íntegro",
            f"ningún estrato demográfico empeora > {EMPEORAMIENTO_MAX_MMHG} mmHg sin justificación firmada",
        ],
        "nota": "La recomendación la decide un humano; este módulo no reentrena.",
    }


def _version(v: str) -> tuple[int, int, int]:
    a, b, c = (int(x) for x in v.split("."))
    return a, b, c


def verificar_politica_reentrenamiento(
    nueva: dict[str, Any],
    anterior: dict[str, Any],
    hashes_test_anteriores: list[str] | None = None,
) -> dict[str, Any]:
    motivos: list[str] = []
    usados = set(hashes_test_anteriores or []) | {anterior.get("test_data_hash")}
    if not nueva.get("test_data_hash") or nueva.get("test_data_hash") in usados:
        motivos.append("R4: el test de la versión nueva ya fue usado por una versión anterior (o falta su hash)")
    if nueva.get("estado_decision") != "DECIDIDO" or not nueva.get("fase4_completa"):
        motivos.append("falta repetir la Fase 4 y el go/no-go con firma nueva (DECIDIDO)")
    vn, va = _version(nueva["version"]), _version(anterior["version"])
    if vn[0] == va[0] and vn[1] == va[1]:
        motivos.append("la versión nueva es PARCHE: un reentrenamiento debe subir MENOR (datos) o MAYOR (features)")
    elif vn <= va:
        motivos.append("la versión nueva no es posterior a la anterior")
    if not nueva.get("linaje_integro"):
        motivos.append("linaje no íntegro")
    obs = str(nueva.get("observaciones_firma", "")).lower()
    for clave, mae_n in (nueva.get("estratos_mae") or {}).items():
        var = clave.split("|")[0]
        mae_a = (anterior.get("estratos_mae") or {}).get(clave)
        if var in VARIABLES_DEMOGRAFICAS_POLITICA and mae_a is not None and mae_n - mae_a > EMPEORAMIENTO_MAX_MMHG:
            if "justific" not in obs:
                motivos.append(f"el estrato {clave} empeora {mae_n - mae_a:.1f} mmHg sin justificación firmada")
    return {"cumple": not motivos, "motivos": motivos}


def info_version(cfg: ConfigFase5, version: str) -> dict[str, Any]:
    from src.mlops.linaje import construir_linaje

    cert = cargar_json(cfg.fase4.test_final) or {}
    dec = cargar_json(cfg.decision) or {}
    est = cargar_json(cfg.out_dir / "estratificacion.json") or {}
    base = (est.get("conjuntos") or {}).get("test")
    if not isinstance(base, dict):
        base = (est.get("conjuntos") or {}).get("dev") or {}
    estratos = {
        f"{var}|{e}": f["mae"]
        for var, v in base.items()
        if isinstance(v, dict) and "estratos" in v
        for e, f in v["estratos"].items()
        if f.get("estado") == "ok"
    }
    return {
        "version": version,
        "test_data_hash": (cert.get("integridad_sha256") or {}).get("test_data_hash"),
        "estado_decision": dec.get("estado"),
        "fase4_completa": (cfg.resumen_fase4).is_file(),
        "linaje_integro": construir_linaje(cfg)["integro"],
        "estratos_mae": estratos,
        "observaciones_firma": dec.get("observaciones", ""),
    }


def item_linaje(cfg: ConfigFase5) -> dict[str, Any]:
    from src.mlops.linaje import construir_linaje

    lin = construir_linaje(cfg)
    return {"ok": lin["integro"], "detalle": lin["problemas"]}


def item_ids(cfg: ConfigFase5) -> dict[str, Any]:
    from src.evaluation.riesgos import escanear_ids

    ids = escanear_ids(raiz=cfg.raiz_escaneo)
    return {"ok": not ids, "detalle": ids}


def item_tabla_restringida(cfg: ConfigFase5) -> dict[str, Any]:
    from src.evaluation.riesgos import revisar_git_privacidad

    g = revisar_git_privacidad()
    return {"ok": bool(g["ok"]), "detalle": g}


def item_registro_experimentos(cfg: ConfigFase5) -> dict[str, Any]:
    ruta = Path(cfg.fase3.log_dir) / "experimentos.jsonl"
    if not ruta.is_file():
        return {"ok": True, "detalle": "sin registros todavía"}
    fechas, invalidas = [], 0
    for i, linea in enumerate(ruta.read_text(encoding="utf-8").splitlines(), start=1):
        if not linea.strip():
            continue
        try:
            fechas.append(json.loads(linea)["fecha"])
        except (json.JSONDecodeError, KeyError):
            invalidas += 1
    monotonas = all(a <= b for a, b in zip(fechas, fechas[1:], strict=False))
    return {"ok": invalidas == 0 and monotonas, "detalle": {"lineas_invalidas": invalidas, "fechas_monotonas": monotonas}}


def item_sandbox(cfg: ConfigFase5) -> dict[str, Any]:
    from src.mlops.registro_modelos import leer_registro

    vs = [v for v, e in leer_registro(cfg)["versiones"].items() if e.get("etapa") == "sandbox"]
    return {"ok": len(vs) <= 1, "detalle": vs}


def item_firma(cfg: ConfigFase5) -> dict[str, Any]:
    dec = cargar_json(cfg.decision) or {}
    aprob = cargar_json(cfg.aprobacion) or {}
    ok = dec.get("estado") == "DECIDIDO" and aprob.get("hash_evidencia") == dec.get("hash_evidencia")
    return {"ok": ok, "detalle": {"estado": dec.get("estado"), "hash_coincide": aprob.get("hash_evidencia") == dec.get("hash_evidencia")}}


def item_alertas(cfg: ConfigFase5) -> dict[str, Any]:
    from src.mlops.monitoreo import leer_jsonl

    alertas = leer_jsonl(cfg.monitoreo_dir / "alertas.jsonl")
    cerradas = {a.get("id_alerta") for a in alertas if a.get("tipo") == "cierre"}
    abiertas = [
        a for i, a in enumerate(alertas)
        if a.get("tipo") != "cierre" and a.get("nivel") in ("alerta", "critico") and str(i) not in cerradas
    ]
    return {"ok": not abiertas, "detalle": {"n_abiertas": len(abiertas)}}


ITEMS_AUDITORIA: tuple[tuple[str, str], ...] = (
    ("1_linaje_integro", "item_linaje"),
    ("2_escaneo_ids_cero", "item_ids"),
    ("3_tabla_restringida_fuera_de_git", "item_tabla_restringida"),
    ("4_registro_experimentos_sin_huecos", "item_registro_experimentos"),
    ("5_una_version_en_sandbox", "item_sandbox"),
    ("6_firma_vigente", "item_firma"),
    ("7_alertas_sin_cerrar", "item_alertas"),
)


def auditoria(cfg: ConfigFase5) -> dict[str, Any]:
    modulo = sys.modules[__name__]
    items = {}
    for nombre, funcion in ITEMS_AUDITORIA:
        r = getattr(modulo, funcion)(cfg)
        items[nombre] = {"color": "verde" if r["ok"] else "rojo", **r}
    return {"fecha_utc": datetime.now(UTC).isoformat(), "items": items,
            "todo_verde": all(i["color"] == "verde" for i in items.values())}


def guardar_auditoria(cfg: ConfigFase5, aud: dict[str, Any]) -> Path:
    cfg.preparar()
    base = f"auditoria_{datetime.now(UTC):%Y%m%d}"
    ruta = cfg.out_dir / f"{base}.json"
    k = 2
    while ruta.exists():
        ruta = cfg.out_dir / f"{base}_{k}.json"
        k += 1
    return escribir_json_atomico(ruta, aud)


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso
    from src.mlops.monitoreo import leer_jsonl, leer_umbrales
    from src.mlops.registro_modelos import version_en_sandbox

    p = argparse.ArgumentParser(description="Fase 5 - Paso 9: mantenimiento")
    p.add_argument("--auditoria", action="store_true", help="checklist trimestral (solo lectura)")
    p.add_argument("--pacientes-nuevos", type=int, default=0)
    args = p.parse_args(argv)
    cfg = ConfigFase5()
    if args.auditoria:
        aud = auditoria(cfg)
        ruta = guardar_auditoria(cfg, aud)
        registrar_paso(cfg.fase4, "auditoria", {"todo_verde": aud["todo_verde"]}, {}, [ruta], fase=5)
        print(f"[auditoria] {ruta} · todo verde = {aud['todo_verde']}")
        return OK
    permitido, motivo, _ = exigir_decision(cfg, "GO_CONDICIONAL")
    if not permitido:
        print(f"AVISO: {motivo}")
        return NO_APLICA
    version = version_en_sandbox(cfg)
    man = cargar_json(cfg.fase4.modelos_dir / version / "manifiesto.json") if version else {}
    cert = cargar_json(cfg.fase4.test_final) or {}
    sol = evaluar_disparadores(
        leer_jsonl(cfg.monitoreo_dir / "alertas.jsonl"),
        (man or {}).get("fecha_utc"),
        args.pacientes_nuevos,
        (cert.get("volumetria") or {}).get("n_pacientes_train_val"),
        leer_umbrales(cfg.monitoreo_cfg) | (cargar_json(cfg.monitoreo_cfg) or {}),
    )
    cfg.preparar()
    ruta = escribir_json_atomico(cfg.out_dir / "solicitud_reentrenamiento.json", {"version": version, **sol})
    registrar_paso(cfg.fase4, "mantenimiento", {"n_disparadores": len(sol["disparadores"])},
                   {"recomendacion": sol["recomendacion"]}, [ruta], fase=5)
    print(f"[mantenimiento] {sol['recomendacion']} · {len(sol['disparadores'])} disparador(es)")
    return OK


if __name__ == "__main__":
    sys.exit(main())
