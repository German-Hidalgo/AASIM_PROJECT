from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from synthetic_fase4 import (  # noqa: F401
    abt_sintetica,
    config_tmp,
    escribir_abt,
    escribir_entradas,
    predicciones_sinteticas,
)

from src.fase5.config_fase5 import ConfigFase5

RAIZ = Path(__file__).resolve().parents[1]
CRITERIOS_F4 = (
    "mae_paciente_vs_dummy",
    "auc_hta_140_paciente",
    "cobertura_intervalo_90",
    "disparidad_mae",
    "igualdad_oportunidad",
    "privacidad_ids",
    "reproducibilidad",
    "escalera_aprobo_modelo",
)
CORTES = {"140": {"youden": 138.0, "sens_090": 132.0, "costo_min": 130.0},
          "130": {"youden": 128.0, "sens_090": 122.0, "costo_min": 120.0}}


def config5_tmp(tmp_path: Path, n_bootstrap: int = 20) -> ConfigFase5:
    f4 = config_tmp(tmp_path, n_bootstrap=n_bootstrap)
    f5 = tmp_path / "fase5"
    reglas = tmp_path / "reglas_go_no_go.json"
    shutil.copy(RAIZ / "config" / "reglas_go_no_go.json", reglas)
    return ConfigFase5(
        fase4=f4,
        out_dir=f5,
        figura_dir=f5 / "figuras",
        tabla_dir=f5 / "tablas",
        reglas=reglas,
        aprobacion=tmp_path / "aprobacion_fase5.json",
        monitoreo_cfg=tmp_path / "monitoreo_fase5.json",
        monitoreo_dir=tmp_path / "monitoreo",
        registro_modelos=tmp_path / "modelos" / "registro.json",
        catalogo_dir=tmp_path / "catalogo",
        muestra_dir=tmp_path / "muestra",
        raiz_escaneo=tmp_path,
        n_bootstrap=n_bootstrap,
    )


def resumen_fase4_sintetico(cfg: ConfigFase5, colores: dict[str, str] | None = None) -> Path:
    criterios = {c: {"valor": 1.0, "color": "verde", "regla": "sintética"} for c in CRITERIOS_F4}
    for c, color in (colores or {}).items():
        criterios[c]["color"] = color
    cfg.fase4.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.resumen_fase4.write_text(json.dumps({"criterios": criterios}), encoding="utf-8")
    return cfg.resumen_fase4


def parametros_fase4(cfg: ConfigFase5, q_90: float = 12.0, cortes: dict | None = None) -> None:
    cfg.fase4.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.fase4.out_dir / "validez_tecnica.json").write_text(
        json.dumps({"parametros_inferencia": {"q_90": q_90, "sigma_residuos": 9.0}}), encoding="utf-8"
    )
    (cfg.fase4.out_dir / "validez_clinica.json").write_text(
        json.dumps({"cortes_congelados": cortes or CORTES}), encoding="utf-8"
    )


def decision_firmada(cfg: ConfigFase5, decision: str = "GO_CONDICIONAL") -> None:
    from src.evaluation.registro import sha256_archivo
    from src.fase5.go_no_go import archivos_evidencia, hash_evidencia, leer_reglas

    if not cfg.resumen_fase4.exists():
        resumen_fase4_sintetico(cfg)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    sem = json.loads(cfg.resumen_fase4.read_text(encoding="utf-8"))
    evidencia = {p.name: sha256_archivo(p) for p in archivos_evidencia(cfg) if p.is_file()}
    h = hash_evidencia(evidencia, leer_reglas(cfg.reglas, sem["criterios"]))
    dec = {"decision_propuesta": decision, "decision_final": decision, "estado": "DECIDIDO",
           "hash_evidencia": h, "archivos_evidencia": evidencia, "criterios": []}
    cfg.decision.write_text(json.dumps(dec), encoding="utf-8")
    cfg.aprobacion.write_text(json.dumps({"hash_evidencia": h, "decision_aprobada": decision}), encoding="utf-8")


def predicciones_con_estrato_degradado(k_mmhg: float, n_pacientes: int = 120, semilla: int = 0) -> pd.DataFrame:
    df = predicciones_sinteticas(n_pacientes=n_pacientes, efecto_paciente=1.0, ruido=2.0, semilla=semilla)
    vit = df["source"] == "VitalDB"
    signo = np.sign(df.loc[vit, "y_pred"] - df.loc[vit, "y_true"]).replace(0, 1)
    df.loc[vit, "y_pred"] = df.loc[vit, "y_pred"] + signo * k_mmhg
    return df


def abt_con_dominios(n_train: int = 60, n_val: int = 100, semilla: int = 0) -> pd.DataFrame:
    abt = abt_sintetica(n_train=n_train, n_val=n_val, n_test=5, semilla=semilla)
    vit = abt["source"] == "VitalDB"
    abt.loc[vit, "feat_ecg_picos_lpm"] += 40.0
    abt.loc[vit, "feat_ppg_curtosis"] += 4.0
    abt.loc[vit, "feat_pat_pendiente_media_ms"] += 60.0
    return abt


def empaquetar_sintetico(dir_modelos: Path, abt: pd.DataFrame, version: str = "1.0.0",
                         hash_datos: str = "h", extra_archivos: dict | None = None) -> Path:
    from src.evaluation.riesgos import referencia_drift
    from src.modeling.escalera_modelos import ajustar_escalon
    from src.serving.empaquetar import empaquetar

    train = abt[abt["split"] == "train"].reset_index(drop=True)
    m = ajustar_escalon("3_ridge_nucleo", train, semilla=1)
    art = {"pipeline": m.pipeline, "estimador": m.estimador, "columnas": m.columnas,
           "escalon": m.id_escalon, "semilla": 1, "target": "sbp_mmhg"}
    par = {"sigma_residuos": 9.0, "q_90": 14.0, "umbrales_hta": [140.0, 130.0],
           "bordes_categoria": [120.0, 140.0], "cortes_decision": CORTES}
    return empaquetar(dir_modelos, art, train, par, version=version, hash_datos=hash_datos,
                      referencia_drift=referencia_drift(train, m.columnas), origen_modelo="prueba",
                      extra_archivos=extra_archivos)
