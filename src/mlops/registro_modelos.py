from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.fase5.config_fase5 import (
    ERROR,
    GUARDA,
    NO_APLICA,
    OK,
    ConfigFase5,
    a_json,
    cargar_json,
    exigir_decision,
)

ETAPAS: tuple[str, ...] = ("candidato", "sandbox", "archivado")


def leer_registro(cfg: ConfigFase5) -> dict[str, Any]:
    return cargar_json(cfg.registro_modelos) or {"versiones": {}}


def guardar_registro_atomico(cfg: ConfigFase5, reg: dict[str, Any]) -> Path:
    ruta = Path(cfg.registro_modelos)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_text(json.dumps(a_json(reg), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, ruta)
    return ruta


def _evento(etapa: str, motivo: str) -> dict[str, str]:
    return {"fecha_utc": datetime.now(UTC).isoformat(), "etapa": etapa, "motivo": motivo}


def _registrar(cfg: ConfigFase5, version: str, etapa: str, motivo: str) -> None:
    from src.evaluation.registro import registrar_paso

    registrar_paso(
        cfg.fase4, "registro_modelos", {}, {"version": version, "etapa": etapa, "motivo": motivo},
        [Path(cfg.registro_modelos)], fase=5,
    )


def registrar_candidato(cfg: ConfigFase5, version: str, motivo: str = "empaquetado") -> dict[str, Any]:
    reg = leer_registro(cfg)
    if version in reg["versiones"]:
        return reg
    cert = cargar_json(cfg.fase4.test_final) or {}
    reg["versiones"][version] = {
        "etapa": "candidato",
        "test_data_hash": (cert.get("integridad_sha256") or {}).get("test_data_hash"),
        "historial": [_evento("candidato", motivo)],
    }
    guardar_registro_atomico(cfg, reg)
    _registrar(cfg, version, "candidato", motivo)
    return reg


def version_en_sandbox(cfg: ConfigFase5) -> str | None:
    vs = [v for v, e in leer_registro(cfg)["versiones"].items() if e.get("etapa") == "sandbox"]
    return vs[0] if vs else None


def archivar(cfg: ConfigFase5, version: str, motivo: str) -> dict[str, Any]:
    reg = leer_registro(cfg)
    if version not in reg["versiones"]:
        raise KeyError(f"La versión {version} no está en el registro.")
    reg["versiones"][version]["etapa"] = "archivado"
    reg["versiones"][version]["historial"].append(_evento("archivado", motivo))
    guardar_registro_atomico(cfg, reg)
    _registrar(cfg, version, "archivado", motivo)
    return reg


def promover(cfg: ConfigFase5, version: str, motivo: str) -> dict[str, Any]:
    from src.evaluation.registro import sha256_archivo
    from src.mlops.linaje import construir_linaje
    from src.serving.inferencia import IntegridadError, ModeloAASIM

    permitido, m, dec = exigir_decision(cfg, "GO_CONDICIONAL")
    if not permitido:
        return {"codigo": NO_APLICA, "motivo": m}
    d = cfg.fase4.modelos_dir / version
    man = d / "manifiesto.json"
    if not man.is_file():
        return {"codigo": ERROR, "motivo": f"no existe la versión {version}"}
    if (dec.get("archivos_evidencia") or {}).get("manifiesto.json") != sha256_archivo(man):
        return {"codigo": GUARDA, "motivo": "la decisión firmada no se tomó con el manifiesto de esta versión"}
    lin = construir_linaje(cfg)
    if not lin["integro"]:
        return {"codigo": GUARDA, "motivo": f"linaje roto: {lin['problemas']}"}
    try:
        ModeloAASIM.cargar(d)
    except IntegridadError as exc:
        return {"codigo": GUARDA, "motivo": f"integridad: {exc}"}
    registrar_candidato(cfg, version, "registrado al promover")
    actual = version_en_sandbox(cfg)
    if actual is not None and actual != version:
        archivar(cfg, actual, f"reemplazada por {version}")
    reg = leer_registro(cfg)
    reg["versiones"][version]["etapa"] = "sandbox"
    reg["versiones"][version]["historial"].append(_evento("sandbox", motivo))
    guardar_registro_atomico(cfg, reg)
    _registrar(cfg, version, "sandbox", motivo)
    return {"codigo": OK, "motivo": f"{version} en sandbox", "registro": reg}


def main(argv: list[str] | None = None) -> int:
    from src.serving.empaquetar import ultima_version

    p = argparse.ArgumentParser(description="Fase 5 - Paso 7.2: registro de modelos")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--listar", action="store_true")
    g.add_argument("--promover", type=str, metavar="VERSION")
    g.add_argument("--archivar", type=str, metavar="VERSION")
    p.add_argument("--motivo", type=str, default="sin motivo")
    args = p.parse_args(argv)
    cfg = ConfigFase5()
    if args.listar:
        print(json.dumps(leer_registro(cfg), indent=2, ensure_ascii=False))
        return OK
    if args.archivar:
        archivar(cfg, args.archivar, args.motivo)
        return OK
    if args.promover:
        r = promover(cfg, args.promover, args.motivo)
        print(f"[registro] {r['motivo']}")
        return int(r["codigo"])
    permitido, motivo, _ = exigir_decision(cfg, "GO_CONDICIONAL")
    if not permitido:
        print(f"AVISO: {motivo}")
        return NO_APLICA
    v = ultima_version(cfg.fase4.modelos_dir)
    if v is None:
        print("AVISO: no hay artefacto empaquetado.")
        return NO_APLICA
    registrar_candidato(cfg, v)
    print(f"[registro] {v} registrada como candidato. Promover es manual: --promover {v}")
    return OK


if __name__ == "__main__":
    sys.exit(main())
