from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

from src.evaluation.registro import sha256_archivo
from src.fase5.config_fase5 import OK, ConfigFase5, cargar_json, escribir_json_atomico

OBLIGATORIOS: tuple[str, ...] = ("predicciones_oof",)
TOLERANCIA_MTIME_S: float = 1.0


def _hash_carpeta(archivos: list[Path]) -> str | None:
    if not archivos:
        return None
    h = hashlib.sha256()
    for f in sorted(archivos):
        h.update(f.name.encode())
        h.update(sha256_archivo(f).encode())
    return h.hexdigest()


def _eslabones(cfg: ConfigFase5) -> list[tuple[str, list[Path]]]:
    from src.serving.empaquetar import ultima_version

    v = ultima_version(cfg.fase4.modelos_dir)
    catalogo = sorted(p for p in Path(cfg.catalogo_dir).glob("*") if p.is_file()) if Path(cfg.catalogo_dir).is_dir() else []
    muestra = sorted(Path(cfg.muestra_dir).glob("ventanas*.csv")) if Path(cfg.muestra_dir).is_dir() else []
    f3 = cfg.fase3
    return [
        ("catalogo", catalogo),
        ("manifiesto_patient_wise", [f3.particion_dir / "manifiesto_patient_wise.json"]),
        ("plan_muestreo", [Path(cfg.muestra_dir) / "plan_muestreo_resumen.json"]),
        ("muestra", muestra),
        ("abt", [f3.abt_dir / "abt_manifest.json"]),
        ("predicciones_oof", [cfg.fase4.oof]),
        ("test_final", [cfg.fase4.test_final]),
        ("artefacto", [cfg.fase4.modelos_dir / v / "manifiesto.json"] if v else []),
        ("decision", [cfg.decision]),
    ]


def construir_linaje(cfg: ConfigFase5) -> dict[str, Any]:
    cadena: list[dict[str, Any]] = []
    problemas: list[dict[str, str]] = []
    padre: dict[str, Any] | None = None
    for nombre, archivos in _eslabones(cfg):
        existentes = [a for a in archivos if a.is_file()]
        if not existentes:
            cadena.append({"eslabon": nombre, "existe": False})
            if nombre in OBLIGATORIOS:
                problemas.append({"eslabon": nombre, "problema": "eslabón obligatorio ausente"})
            continue
        sha = sha256_archivo(existentes[0]) if len(existentes) == 1 else _hash_carpeta(existentes)
        mtime = max(a.stat().st_mtime for a in existentes)
        fila = {
            "eslabon": nombre,
            "existe": True,
            "ruta": str(existentes[0] if len(existentes) == 1 else existentes[0].parent),
            "sha256": sha,
            "sha256_padre": padre["sha256"] if padre else None,
            "eslabon_padre": padre["eslabon"] if padre else None,
            "fecha_mtime": mtime,
        }
        if padre and mtime + TOLERANCIA_MTIME_S < padre["fecha_mtime"]:
            problemas.append(
                {"eslabon": nombre, "problema": f"más antiguo que su padre ({padre['eslabon']}): regenerar lo que sigue"}
            )
        cadena.append(fila)
        padre = fila

    reales = {f["eslabon"]: f for f in cadena if f.get("existe")}
    art = next((Path(f["ruta"]) for f in cadena if f["eslabon"] == "artefacto" and f.get("existe")), None)
    if art is not None and "predicciones_oof" in reales:
        man = cargar_json(art) or {}
        if man.get("hash_datos") and man["hash_datos"] != reales["predicciones_oof"]["sha256"]:
            problemas.append({"eslabon": "predicciones_oof",
                              "problema": "no coincide con hash_datos del manifiesto del artefacto"})
    cert = cargar_json(cfg.fase4.test_final)
    if cert:
        if cfg.fase4.test.is_file() and cert.get("sha256_predicciones_test") and (
            cert["sha256_predicciones_test"] != sha256_archivo(cfg.fase4.test)
        ):
            problemas.append({"eslabon": "test_final", "problema": "predicciones_test.csv no coincide con el certificado"})
        if not (cert.get("integridad_sha256") or {}).get("dev_data_hash"):
            problemas.append({"eslabon": "test_final", "problema": "falta dev_data_hash en el certificado"})
    man_abt = cargar_json(cfg.fase3.abt_dir / "abt_manifest.json")
    if man_abt and man_abt.get("archivo"):
        archivo = cfg.fase3.abt_dir / man_abt["archivo"]
        if archivo.is_file() and man_abt.get("sha256") != sha256_archivo(archivo):
            problemas.append({"eslabon": "abt", "problema": "el archivo de la ABT no coincide con su manifiesto"})
    return {"cadena": cadena, "problemas": problemas, "integro": not problemas}


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso

    argparse.ArgumentParser(description="Fase 5 - Paso 7.1: linaje de datos y modelo").parse_args(argv)
    cfg = ConfigFase5()
    cfg.preparar()
    lin = construir_linaje(cfg)
    ruta = escribir_json_atomico(cfg.out_dir / "linaje.json", lin)
    registrar_paso(cfg.fase4, "linaje", {"integro": lin["integro"]}, {}, [ruta], fase=5)
    print(f"[linaje] íntegro = {lin['integro']}")
    for pr in lin["problemas"]:
        print(f"  - {pr['eslabon']}: {pr['problema']}")
    return OK


if __name__ == "__main__":
    sys.exit(main())
