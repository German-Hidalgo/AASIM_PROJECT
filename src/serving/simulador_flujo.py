from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ESCENARIOS: tuple[str, ...] = ("base", "solo_vitaldb", "ruido", "calidad_baja", "sesgo_etiqueta")
SAL_ID_OPACO = "aasim-sandbox"


def id_opaco(subject_id: str) -> str:
    return hashlib.sha256(f"{SAL_ID_OPACO}:{subject_id}".encode()).hexdigest()[:16]


def generar_escenario(
    val: pd.DataFrame, columnas: list[str], escenario: str, semilla: int, target: str = "sbp_mmhg"
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if escenario not in ESCENARIOS:
        raise ValueError(f"Escenario desconocido: {escenario}. Válidos: {ESCENARIOS}")
    rng = np.random.default_rng(semilla)
    d = val.sort_values(["subject_id", "win_index"]).reset_index(drop=True)
    if escenario == "solo_vitaldb" and "source" in d.columns:
        d = d.loc[d["source"] == "VitalDB"].reset_index(drop=True)
    d = d.assign(quality_flag=d["quality_flag"] if "quality_flag" in d.columns else 0)
    if escenario == "ruido":
        x = d[columnas].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        d = d.assign(**dict(zip(columnas, (x * (1 + rng.normal(0, 0.3, x.shape))).T, strict=True)))
    if escenario == "calidad_baja":
        malas = rng.random(len(d)) < 0.40
        d = d.assign(quality_flag=np.where(malas, 1, d["quality_flag"]))
    sesgo = 15.0 if escenario == "sesgo_etiqueta" else 0.0
    ventanas, etiquetas = [], []
    contexto = [c for c in ("source", "age", "biological_sex") if c in d.columns]
    for _, f in d.iterrows():
        io = id_opaco(str(f["subject_id"]))
        v = {c: (None if pd.isna(f[c]) else float(f[c])) for c in columnas}
        v.update({c: f[c] for c in contexto})
        v.update({"quality_flag": int(f["quality_flag"]), "id_opaco": io,
                  "win_index": int(f["win_index"]), "escenario": escenario})
        ventanas.append(v)
        etiquetas.append({"id_opaco": io, "win_index": int(f["win_index"]), "escenario": escenario,
                          "sbp_real": float(f[target]) + sesgo})
    return ventanas, etiquetas


def _escribir_jsonl(ruta: Path, lineas: list[dict[str, Any]]) -> None:
    from src.evaluation.config_fase4 import a_json

    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(a_json(x), ensure_ascii=False) + "\n" for x in lineas))


def simular_en_proceso(
    modelo: Any,
    ventanas: list[dict[str, Any]],
    etiquetas: list[dict[str, Any]],
    dir_monitoreo: Path,
    lote: int = 100,
) -> int:
    from src.serving.servidor import RegistroPredicciones, procesar_ventanas

    reg = RegistroPredicciones(Path(dir_monitoreo) / "predicciones.jsonl")
    version = str(modelo.manifiesto.get("version", ""))
    for i in range(0, len(ventanas), lote):
        procesar_ventanas(modelo, ventanas[i : i + lote], reg, version)
    _escribir_jsonl(Path(dir_monitoreo) / "etiquetas.jsonl", etiquetas)
    return len(ventanas)


def simular_http(url: str, ventanas: list[dict[str, Any]], etiquetas: list[dict[str, Any]],
                 dir_monitoreo: Path, lote: int = 100) -> int:
    for i in range(0, len(ventanas), lote):
        datos = json.dumps({"ventanas": ventanas[i : i + lote]}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/predecir", data=datos,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
            r.read()
    _escribir_jsonl(Path(dir_monitoreo) / "etiquetas.jsonl", etiquetas)
    return len(ventanas)


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.config_fase4 import cargar_abt_fase4
    from src.evaluation.registro import registrar_paso
    from src.fase5.config_fase5 import ERROR, NO_APLICA, OK, ConfigFase5, exigir_decision
    from src.mlops.registro_modelos import version_en_sandbox
    from src.serving.inferencia import ModeloAASIM

    p = argparse.ArgumentParser(description="Fase 5 - Paso 6: replay en sandbox")
    p.add_argument("--escenarios", nargs="+", default=list(ESCENARIOS), choices=ESCENARIOS)
    p.add_argument("--url", type=str, default=None, help="servidor local; sin él, en proceso")
    p.add_argument("--en-proceso", action="store_true", help="(por defecto si no hay --url)")
    p.add_argument("--lote", type=int, default=100)
    args = p.parse_args(argv)
    cfg = ConfigFase5()
    permitido, motivo, _ = exigir_decision(cfg, "GO_CONDICIONAL")
    if not permitido:
        print(f"AVISO: no se simula: {motivo}")
        return NO_APLICA
    version = version_en_sandbox(cfg)
    if version is None:
        print("AVISO: no hay versión en sandbox (python -m src.mlops.registro_modelos --promover <v>).")
        return NO_APLICA
    dir_modelo = cfg.fase4.modelos_dir / version
    modelo = ModeloAASIM.cargar(dir_modelo)
    try:
        abt = cargar_abt_fase4(cfg.fase4)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return ERROR
    val = abt[abt["split"] == "val"].reset_index(drop=True)
    dir_sim = cfg.monitoreo_dir / "simulacion"
    if dir_sim.exists():
        import shutil

        shutil.rmtree(dir_sim)
    dir_sim.mkdir(parents=True)
    total = 0
    for k, esc in enumerate(args.escenarios):
        ventanas, etiquetas = generar_escenario(val, modelo.columnas, esc, cfg.semilla + k, cfg.fase3.target)
        if args.url:
            total += simular_http(args.url, ventanas, etiquetas, dir_sim, args.lote)
        else:
            total += simular_en_proceso(modelo, ventanas, etiquetas, dir_sim, args.lote)
        print(f"[simulacion] {esc}: {len(ventanas)} ventanas")
    registrar_paso(cfg.fase4, "simulacion", {"n_ventanas": total}, {"escenarios": args.escenarios,
                   "version": version}, [dir_sim / "predicciones.jsonl"], fase=5)
    return OK


if __name__ == "__main__":
    sys.exit(main())
