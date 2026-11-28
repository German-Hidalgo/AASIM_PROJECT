from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.config_fase4 import (  # noqa: F401
    DECLARACION_REGULATORIA,
    ConfigFase4,
    EntradaFaltanteError,
    a_json,
    cargar_json,
)
from src.modeling.config import _ROOT, SEMILLA_DEFAULT

OUT5 = _ROOT / "results" / "evaluation" / "fase5"

OK, ERROR, GUARDA, NO_APLICA, ALERTA = 0, 1, 2, 3, 4

ORDEN_DECISION: dict[str, int] = {"NO_GO": 0, "GO_CONDICIONAL": 1, "GO": 2}
TECHO_REGULATORIO = "sandbox de investigación (replay, modo sombra); nunca uso clínico"


@dataclass(frozen=True)
class ConfigFase5:
    semilla: int = SEMILLA_DEFAULT
    fase4: ConfigFase4 = field(default_factory=ConfigFase4)
    out_dir: Path = OUT5
    figura_dir: Path = OUT5 / "figuras"
    tabla_dir: Path = OUT5 / "tablas"
    reglas: Path = _ROOT / "config" / "reglas_go_no_go.json"
    aprobacion: Path = _ROOT / "config" / "aprobacion_fase5.json"
    monitoreo_cfg: Path = _ROOT / "config" / "monitoreo_fase5.json"
    monitoreo_dir: Path = _ROOT / "build" / "monitoreo"
    registro_modelos: Path = _ROOT / "build" / "modelos" / "registro.json"
    catalogo_dir: Path = _ROOT / "data" / "processed" / "pulsedb_catalogo"
    muestra_dir: Path = _ROOT / "data" / "processed" / "pulsedb_muestra"
    raiz_escaneo: Path = _ROOT
    n_bootstrap: int = 1000
    alfa_ic: float = 0.05
    min_pacientes_estrato: int = 20
    min_celda_publicable: int = 5
    min_positivos: int = 10
    prevalencia_rara: float = 0.10
    umbrales_raros: tuple[float, ...] = (160.0, 180.0)
    umbral_hipotension: float = 90.0
    dif_clinica_mmhg: float = 2.0

    @property
    def fase3(self):
        return self.fase4.fase3

    @property
    def resumen_fase4(self) -> Path:
        return self.fase4.out_dir / "resumen_fase4.json"

    @property
    def decision(self) -> Path:
        return self.out_dir / "decision_go_no_go.json"

    def preparar(self) -> None:
        for d in (self.out_dir, self.figura_dir, self.tabla_dir):
            d.mkdir(parents=True, exist_ok=True)


def escribir_json_atomico(ruta: Path, datos: dict[str, Any], con_declaracion: bool = True) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if con_declaracion:
        datos = {"declaracion_regulatoria": DECLARACION_REGULATORIA, **datos}
    tmp = ruta.with_name(ruta.name + ".tmp")
    tmp.write_text(json.dumps(a_json(datos), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, ruta)
    return ruta


def _dir_ultima_version(cfg: ConfigFase5) -> Path | None:
    from src.serving.empaquetar import ultima_version

    v = ultima_version(cfg.fase4.modelos_dir)
    return None if v is None else cfg.fase4.modelos_dir / v


def cargar_parametros_congelados(cfg: ConfigFase5) -> dict[str, Any]:
    from src.evaluation.validez_clinica import CRITERIO_OPERATIVO

    tec = cargar_json(cfg.fase4.out_dir / "validez_tecnica.json") or {}
    clin = cargar_json(cfg.fase4.out_dir / "validez_clinica.json") or {}
    par_f4 = tec.get("parametros_inferencia") or {}
    cortes_f4 = clin.get("cortes_congelados")
    hay_f4 = bool(par_f4.get("q_90") is not None and cortes_f4)

    d = _dir_ultima_version(cfg)
    par_art = cargar_json(d / "parametros_inferencia.json") if d is not None else None
    if par_art:
        cortes_art = par_art.get("cortes_decision") or {}
        return {
            "q_90": par_art.get("q_90"),
            "sigma_residuos": par_art.get("sigma_residuos"),
            "cortes": cortes_art,
            "criterio_operativo": CRITERIO_OPERATIVO,
            "fuente": f"artefacto {d.name}",
            "version_artefacto": d.name,
            "discrepancia_parametros": bool(hay_f4 and cortes_art != cortes_f4),
        }
    if hay_f4:
        return {
            "q_90": par_f4.get("q_90"),
            "sigma_residuos": par_f4.get("sigma_residuos"),
            "cortes": cortes_f4,
            "criterio_operativo": CRITERIO_OPERATIVO,
            "fuente": "fase4 (validez_tecnica.json + validez_clinica.json)",
            "version_artefacto": None,
            "discrepancia_parametros": False,
        }
    raise EntradaFaltanteError(
        "No hay parámetros congelados: corra antes --fase 4 (validez_tec, validez_clin)."
    )


def cargar_conjuntos(cfg: ConfigFase5) -> tuple[str, str, dict[str, pd.DataFrame | None]]:
    from src.evaluation.config_fase4 import cargar_oof, cargar_test, escalon_seleccionado

    oof = cargar_oof(cfg.fase4)
    escalon, origen = escalon_seleccionado(cfg.fase4, oof, con_origen=True)
    dev = oof[oof["escalon"] == escalon].reset_index(drop=True)
    test = cargar_test(cfg.fase4)
    return escalon, origen, {"dev": dev, "test": test if test is not None and not test.empty else None}


def exigir_decision(cfg: ConfigFase5, minima: str = "GO_CONDICIONAL") -> tuple[bool, str, dict[str, Any]]:
    dec = cargar_json(cfg.decision)
    if not dec:
        return False, "no hay decision_go_no_go.json: corra antes --fase 5 --pasos go_no_go", {}
    if dec.get("estado") != "DECIDIDO":
        return False, f"decisión no firmada (estado {dec.get('estado')})", dec
    from src.evaluation.registro import sha256_archivo
    from src.fase5.go_no_go import archivos_evidencia, hash_evidencia, leer_reglas

    sem = cargar_json(cfg.resumen_fase4) or {}
    try:
        reglas = leer_reglas(cfg.reglas, sem.get("criterios", {}))
    except Exception as exc:  # noqa: BLE001
        return False, f"no se pudo verificar la evidencia: {exc}", dec
    actual = hash_evidencia(
        {p.name: sha256_archivo(p) for p in archivos_evidencia(cfg) if p.is_file()}, reglas
    )
    if actual != dec.get("hash_evidencia"):
        return False, "la evidencia cambió desde la firma: corra --pasos go_no_go y vuelva a firmar", dec
    aprob = cargar_json(cfg.aprobacion) or {}
    if aprob.get("hash_evidencia") != dec.get("hash_evidencia"):
        return False, "la firma no cita el hash de evidencia vigente", dec
    final = dec.get("decision_final") or dec.get("decision_propuesta")
    if ORDEN_DECISION.get(final, -1) < ORDEN_DECISION[minima]:
        return False, f"decisión {final} < {minima}: la Parte B no se activa", dec
    return True, f"decisión {final} firmada", dec
