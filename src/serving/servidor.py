from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd

HOST = "127.0.0.1"
MAX_VENTANAS = 1000
MAX_BYTES = 2 * 1024 * 1024
DECLARACION = "Prueba de concepto académica. No apto para diagnóstico clínico."
CAMPOS_CONTEXTO = ("id_opaco", "win_index", "escenario")


class RegistroPredicciones:
    def __init__(self, ruta: Path) -> None:
        self.ruta = Path(ruta)
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def escribir(self, lineas: list[dict[str, Any]]) -> None:
        from src.evaluation.config_fase4 import a_json

        texto = "".join(json.dumps(a_json(linea), ensure_ascii=False) + "\n" for linea in lineas)
        with self._lock, open(self.ruta, "a", encoding="utf-8") as f:
            f.write(texto)


def contiene_id(ventana: dict[str, Any]) -> bool:
    from src.evaluation.riesgos import PATRON_ID

    for k, v in ventana.items():
        for texto in (k, v):
            if isinstance(texto, str) and PATRON_ID.search(texto.encode("utf-8", "ignore")):
                return True
    return False


def _rechazo_id() -> dict[str, Any]:
    return {
        "sbp_pred_mmhg": None,
        "intervalo_90": None,
        "categoria": None,
        "estado": "rechazada",
        "motivo_rechazo": "id_no_anonimizado",
        "advertencia": None,
    }


def procesar_ventanas(
    modelo: Any, ventanas: list[dict[str, Any]], registro: RegistroPredicciones | None, version: str
) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    sospechosas = {i for i, v in enumerate(ventanas) if contiene_id(v)}
    limpias = [i for i in range(len(ventanas)) if i not in sospechosas]
    regs_ok: list[dict[str, Any]] = []
    salida = None
    if limpias:
        salida = modelo.predecir(pd.DataFrame([ventanas[i] for i in limpias]).reset_index(drop=True))
        regs_ok = modelo.a_registros(salida)
    lat = 1e3 * (time.perf_counter() - t0) / max(len(ventanas), 1)
    respuesta: list[dict[str, Any]] = []
    lineas: list[dict[str, Any]] = []
    fecha = datetime.now(UTC).isoformat()
    j = 0
    for i, v in enumerate(ventanas):
        if i in sospechosas:
            r = {**_rechazo_id(), **{f"prob_hta_{int(u)}": None for u in modelo.umbrales_hta}}
            respuesta.append(r)
            lineas.append({"fecha_utc": fecha, "version": version, "estado": "rechazada",
                           "motivo_rechazo": "id_no_anonimizado", "latencia_ms": lat})
            continue
        r = regs_ok[j]
        fila_salida = salida.iloc[j]
        j += 1
        respuesta.append({**r, **({"id_opaco": v["id_opaco"]} if "id_opaco" in v else {})})
        lineas.append(
            {
                "fecha_utc": fecha,
                "version": version,
                **{c: v.get(c) for c in CAMPOS_CONTEXTO if c in v},
                "features": {c: v.get(c) for c in modelo.columnas},
                "estado": r["estado"],
                "motivo_rechazo": r["motivo_rechazo"],
                "advertencia": r["advertencia"],
                "sbp_pred_mmhg": r["sbp_pred_mmhg"],
                "intervalo_90": r["intervalo_90"],
                "campos_fuera_de_rango": fila_salida.get("campos_fuera_de_rango"),
                "latencia_ms": lat,
            }
        )
    if registro is not None:
        registro.escribir(lineas)
    return respuesta


def _manejador(modelo: Any, registro: RegistroPredicciones, version: str, decision: str):
    class Manejador(BaseHTTPRequestHandler):
        server_version = "AASIM-sandbox"

        def log_message(self, *args: Any) -> None:
            return

        def _json(self, codigo: int, cuerpo: dict[str, Any]) -> None:
            datos = json.dumps(cuerpo, ensure_ascii=False).encode("utf-8")
            self.send_response(codigo)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(datos)))
            self.end_headers()
            self.wfile.write(datos)

        def do_GET(self) -> None:  # noqa: N802
            try:
                if self.path == "/salud":
                    self._json(200, {"estado": "ok", "version": version, "decision": decision,
                                     "declaracion": DECLARACION})
                elif self.path == "/version":
                    man = {k: v for k, v in modelo.manifiesto.items() if k != "entorno"}
                    self._json(200, man)
                else:
                    self._json(404, {"error": "ruta no encontrada"})
            except Exception:  # noqa: BLE001
                self._json(500, {"error": "error interno"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                if self.path != "/predecir":
                    self._json(404, {"error": "ruta no encontrada"})
                    return
                largo = int(self.headers.get("Content-Length") or 0)
                if largo > MAX_BYTES:
                    self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"cuerpo > {MAX_BYTES} bytes"})
                    return
                try:
                    cuerpo = json.loads(self.rfile.read(largo).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._json(400, {"error": f"JSON inválido: {exc.msg if hasattr(exc, 'msg') else 'codificación'}"})
                    return
                ventanas = cuerpo.get("ventanas") if isinstance(cuerpo, dict) else None
                if not isinstance(ventanas, list) or not all(isinstance(v, dict) for v in ventanas):
                    self._json(400, {"error": "se espera {'ventanas': [ {...}, ... ]}"})
                    return
                if len(ventanas) > MAX_VENTANAS:
                    self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"más de {MAX_VENTANAS} ventanas"})
                    return
                preds = procesar_ventanas(modelo, ventanas, registro, version)
                self._json(200, {"predicciones": preds, "declaracion": DECLARACION})
            except Exception:  # noqa: BLE001
                self._json(500, {"error": "error interno"})

    return Manejador


def crear_servidor(
    dir_modelo: Path, puerto: int = 8765, dir_monitoreo: Path | None = None, decision: str = ""
) -> ThreadingHTTPServer:
    from src.modeling.config import _ROOT
    from src.serving.inferencia import ModeloAASIM

    modelo = ModeloAASIM.cargar(Path(dir_modelo))
    version = str(modelo.manifiesto.get("version", Path(dir_modelo).name))
    registro = RegistroPredicciones(
        Path(dir_monitoreo or _ROOT / "build" / "monitoreo") / "predicciones.jsonl"
    )
    return ThreadingHTTPServer((HOST, puerto), _manejador(modelo, registro, version, decision))


def main(argv: list[str] | None = None) -> int:
    from src.fase5.config_fase5 import GUARDA, NO_APLICA, ConfigFase5, exigir_decision
    from src.mlops.registro_modelos import version_en_sandbox

    p = argparse.ArgumentParser(description="AASIM - servidor sandbox (modo sombra)")
    p.add_argument("--modelo", type=Path, required=True)
    p.add_argument("--puerto", type=int, default=8765)
    args = p.parse_args(argv)
    cfg = ConfigFase5()
    permitido, motivo, dec = exigir_decision(cfg, "GO_CONDICIONAL")
    if not permitido:
        print(f"AVISO: el sandbox no se activa: {motivo}")
        return NO_APLICA
    v_sb = version_en_sandbox(cfg)
    if v_sb is None or Path(args.modelo).name != v_sb:
        print(
            f"ERROR: solo se sirve la versión en sandbox ({v_sb}); "
            "promuévala con: python -m src.mlops.registro_modelos --promover <v>"
        )
        return GUARDA
    srv = crear_servidor(args.modelo, args.puerto, cfg.monitoreo_dir, dec.get("decision_final", ""))
    print(f"[servidor] http://{HOST}:{srv.server_address[1]} · {DECLARACION}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
