from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pandas as pd

ESQUEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"
CATEGORIAS_PAS: tuple[str, ...] = ("normotenso", "elevada", "hipertensa")
CAMPOS_CALIDAD: tuple[str, ...] = ("quality_flag", "bsqi", "ksqi", "psqi", "ssqi", "sqi_composite")


def generar_esquema_entrada(train: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    props: dict[str, Any] = {}
    for c in cols:
        x = pd.to_numeric(train[c], errors="coerce").to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        prop: dict[str, Any] = {"type": "number"}
        if x.size:
            prop["minimum"] = float(np.percentile(x, 0.5))
            prop["maximum"] = float(np.percentile(x, 99.5))
        props[c] = prop
    props["quality_flag"] = {"type": "integer", "enum": [0, 1]}
    for c in CAMPOS_CALIDAD[1:]:
        props[c] = {"type": "number"}
    return {
        "$schema": ESQUEMA_DRAFT,
        "title": "Ventana AASIM",
        "description": "Características de una ventana de 10 s (ECG + PPG).",
        "type": "object",
        "required": [*cols, "quality_flag"],
        "properties": props,
        "additionalProperties": True,
    }


def esquema_estricto(esquema: dict[str, Any]) -> dict[str, Any]:
    e = copy.deepcopy(esquema)
    for prop in e.get("properties", {}).values():
        prop.pop("minimum", None)
        prop.pop("maximum", None)
    return e


def esquema_rango(esquema: dict[str, Any]) -> dict[str, Any]:
    props = {
        k: {kk: vv for kk, vv in v.items() if kk in ("minimum", "maximum")}
        for k, v in esquema.get("properties", {}).items()
        if "minimum" in v or "maximum" in v
    }
    return {"$schema": ESQUEMA_DRAFT, "type": "object", "properties": props}


def generar_esquema_salida(umbrales_hta: tuple[float, ...] = (140.0, 130.0)) -> dict[str, Any]:
    num_o_nulo = {"type": ["number", "null"]}
    props: dict[str, Any] = {
        "sbp_pred_mmhg": num_o_nulo,
        "intervalo_90": {
            "oneOf": [
                {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                {"type": "null"},
            ]
        },
        "categoria": {"enum": [*CATEGORIAS_PAS, None]},
        "estado": {"enum": ["ok", "rechazada"]},
        "motivo_rechazo": {"type": ["string", "null"]},
        "advertencia": {"type": ["string", "null"]},
    }
    for u in umbrales_hta:
        props[f"prob_hta_{int(u)}"] = {"type": ["number", "null"], "minimum": 0, "maximum": 1}
    return {
        "$schema": ESQUEMA_DRAFT,
        "title": "Predicción AASIM",
        "description": (
            "Prueba de concepto académica. No apto para diagnóstico clínico."
        ),
        "type": "object",
        "required": ["sbp_pred_mmhg", "intervalo_90", "categoria", "estado",
                     "motivo_rechazo", "advertencia",
                     *[f"prob_hta_{int(u)}" for u in umbrales_hta]],
        "properties": props,
        "additionalProperties": True,
    }


def fila_a_json(fila: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in fila.items():
        if isinstance(v, np.integer):
            v = int(v)
        elif isinstance(v, np.floating):
            v = float(v)
        elif isinstance(v, np.bool_):
            v = bool(v)
        out[str(k)] = v
    return out


def valores_no_finitos(fila: dict[str, Any], cols: list[str]) -> list[str]:
    malos = []
    for c in cols:
        if c not in fila:
            continue
        v = fila[c]
        if isinstance(v, int | float | np.integer | np.floating) and not isinstance(v, bool):
            if not math.isfinite(float(v)):
                malos.append(c)
    return malos
