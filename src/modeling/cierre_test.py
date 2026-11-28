from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import SEMILLA_DEFAULT, ConfigFase3
from src.modeling.escalera_modelos import (
    COLUMNAS_META,
    ajustar_escalon,
    normalizar_escalon,
    predecir_escalon,
    tabla_predicciones,
)
from src.modeling.validation import metricas_regresion

DECLARACION = (
    "FASE EXPLORATORIA / PRUEBA DE CONCEPTO - Sin autorización formal de Fase 2 "
    "(Puertas G1, G5, G6, G8 no cumplidas). No apto para diagnóstico clínico."
)


def sha256_datos(df: pd.DataFrame) -> str:
    contenido = pd.util.hash_pandas_object(df, index=True).to_numpy()
    return hashlib.sha256(contenido.tobytes()).hexdigest()


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _equidad(test_analisis: pd.DataFrame, target: str) -> tuple[dict[str, Any], dict[str, float]]:
    equidad: dict[str, Any] = {}
    agregados: dict[str, tuple[str, str]] = {
        "error_abs": ("error_abs", "mean"),
        "pas_mediana": (target, "median"),
    }
    for col in ("age", "biological_sex", "source"):
        if col in test_analisis.columns and test_analisis[col].notna().any():
            agregados[col] = (col, "first")
    por_paciente = test_analisis.groupby("subject_id").agg(**agregados)

    if "age" in por_paciente.columns:
        por_paciente["edad_65"] = np.where(por_paciente["age"] >= 65.0, ">=65", "<65")
        equidad["edad"] = por_paciente.groupby("edad_65")["error_abs"].mean().to_dict()
    if "biological_sex" in por_paciente.columns:
        equidad["sexo"] = por_paciente.groupby("biological_sex")["error_abs"].mean().to_dict()
    if "source" in por_paciente.columns:
        equidad["fuente"] = por_paciente.groupby("source")["error_abs"].mean().to_dict()
    por_paciente["hipertenso"] = np.where(
        por_paciente["pas_mediana"] >= 140.0, "PAS>=140", "PAS<140"
    )
    equidad["estrato_pas"] = por_paciente.groupby("hipertenso")["error_abs"].mean().to_dict()
    equidad["n_pacientes_por_subgrupo"] = {
        sub: por_paciente.groupby(col).size().to_dict()
        for sub, col in (
            ("edad", "edad_65"),
            ("sexo", "biological_sex"),
            ("fuente", "source"),
            ("estrato_pas", "hipertenso"),
        )
        if col in por_paciente.columns
    }

    cocientes: dict[str, float] = {}
    for sub, valores in equidad.items():
        if sub == "n_pacientes_por_subgrupo":
            continue
        vals = [v for v in valores.values() if np.isfinite(v) and v > 0]
        if len(vals) >= 2:
            cocientes[sub] = round(float(max(vals) / min(vals)), 2)
    return equidad, cocientes


def _certificado(
    modelo_nombre: str,
    dev_sujetos: pd.Series,
    n_ventanas_dev: int,
    test_df: pd.DataFrame,
    target: str,
    pred_test: np.ndarray,
    pred_dum_test: np.ndarray,
    hashes: dict[str, str],
) -> dict[str, Any]:
    from src.modeling.validacion_cruzada import mae_por_paciente

    y_test = test_df[target].to_numpy(dtype=float)
    sujetos_test = test_df["subject_id"].astype(str).to_numpy()
    m_dum = metricas_regresion(y_test, pred_dum_test)
    mae_dum_paciente = mae_por_paciente(y_test, pred_dum_test, sujetos_test)
    m_test = metricas_regresion(y_test, pred_test)
    mae_test_paciente = mae_por_paciente(y_test, pred_test, sujetos_test)
    mejora_pct = (
        float(100.0 * (mae_dum_paciente - mae_test_paciente) / mae_dum_paciente)
        if mae_dum_paciente > 0
        else 0.0
    )

    test_analisis = test_df.copy()
    test_analisis["error_abs"] = np.abs(y_test - pred_test)
    equidad, cocientes = _equidad(test_analisis, target)

    return {
        "fecha_evaluacion_utc": datetime.now(UTC).isoformat(),
        "declaracion_regulatoria": DECLARACION,
        "integridad_sha256": hashes,
        "volumetria": {
            "n_pacientes_train_val": int(dev_sujetos.nunique()),
            "n_ventanas_train_val": int(n_ventanas_dev),
            "n_pacientes_test": int(test_df["subject_id"].nunique()),
            "n_ventanas_test": len(test_df),
        },
        "modelo_evaluado": modelo_nombre,
        "metricas_dummy_test": {
            "mae_ventana": float(m_dum["mae"]),
            "mae_por_paciente": float(mae_dum_paciente),
            "rmse": float(m_dum["rmse"]),
        },
        "metricas_modelo_test": {
            "mae_ventana": float(m_test["mae"]),
            "mae_por_paciente": float(mae_test_paciente),
            "rmse": float(m_test["rmse"]),
            "r_pearson": float(m_test["r_pearson"]),
            "mejora_vs_dummy_pct": round(mejora_pct, 2),
        },
        "analisis_equidad": equidad,
        "cocientes_disparidad": cocientes,
        "cumple_criterio_equidad_1_25": (
            all(c <= 1.25 for c in cocientes.values()) if cocientes else None
        ),
        "evaluacion_test_congelado_completada": True,
    }


def evaluar_test_congelado(
    abt: pd.DataFrame,
    target: str = "sbp_mmhg",
    modelo_nombre: str = "ridge_nucleo",
    semilla: int = SEMILLA_DEFAULT,
    exigir_confirmacion: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    from sklearn.dummy import DummyRegressor

    id_escalon = normalizar_escalon(modelo_nombre)
    if id_escalon == "5_red_hibrida":
        raise NotImplementedError(
            "La red híbrida usa secuencias de latidos, no la ABT: use "
            "evaluar_test_hibrida (cierre_test --secuencias)."
        )

    train_df = abt[abt["split"] == "train"].copy().reset_index(drop=True)
    val_df = abt[abt["split"] == "val"].copy().reset_index(drop=True)
    test_df = abt[abt["split"] == "test"].copy().reset_index(drop=True)

    if test_df.empty:
        raise ValueError("No se encontraron registros de 'test' en la ABT.")

    dev_df = pd.concat([train_df, val_df], ignore_index=True) if not val_df.empty else train_df
    modelo = ajustar_escalon(id_escalon, dev_df, target=target, semilla=semilla)
    cols_uso = modelo.columnas

    hashes = {
        "dev_data_hash": sha256_datos(dev_df[cols_uso]),
        "test_data_hash": sha256_datos(test_df[cols_uso]),
    }

    y_dev = dev_df[target].to_numpy(dtype=float)
    dum = DummyRegressor(strategy="mean").fit(np.zeros((len(y_dev), 1)), y_dev)
    pred_dum_test = dum.predict(np.zeros((len(test_df), 1)))

    pred_test = predecir_escalon(modelo, test_df)

    cert = _certificado(
        id_escalon,
        dev_df["subject_id"].astype(str),
        len(dev_df),
        test_df,
        target,
        pred_test,
        pred_dum_test,
        hashes,
    )
    cert["columnas_modelo"] = list(cols_uso)
    if modelo.n_arboles is not None:
        cert["n_arboles_lightgbm"] = modelo.n_arboles

    if out_dir is not None:
        import joblib

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_df = tabla_predicciones(test_df, pred_test, id_escalon, target)
        ruta_pred = out_dir / "predicciones_test.csv"
        pred_df.to_csv(ruta_pred, index=False)
        dir_modelo = out_dir / "modelo_final"
        dir_modelo.mkdir(parents=True, exist_ok=True)
        ruta_modelo = dir_modelo / "modelo.joblib"
        joblib.dump(
            {
                "pipeline": modelo.pipeline,
                "estimador": modelo.estimador,
                "columnas": list(cols_uso),
                "escalon": id_escalon,
                "semilla": semilla,
                "target": target,
                "n_arboles": modelo.n_arboles,
            },
            ruta_modelo,
        )
        cert["sha256_predicciones_test"] = sha256_archivo(ruta_pred)
        cert["sha256_modelo"] = sha256_archivo(ruta_modelo)
        cert["artefactos"] = {
            "predicciones_test": str(ruta_pred.name),
            "modelo": str(ruta_modelo.relative_to(out_dir)),
        }
    return cert


def evaluar_test_hibrida(
    abt: pd.DataFrame,
    dir_secuencias: Path,
    target: str = "sbp_mmhg",
    semilla: int = SEMILLA_DEFAULT,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    import torch

    from src.features.secuencias_latidos import cargar_particion
    from src.modeling.escalera_modelos import _mascara, _separar_early_stop
    from src.modeling.red_hibrida import (
        ConfigHibrida,
        RedHibrida,
        _concatenar,
        _subconjunto,
        contar_parametros,
        dimensionar_para,
    )

    pool = cargar_particion(dir_secuencias, "train")
    try:
        pool = _concatenar(pool, cargar_particion(dir_secuencias, "val"))
    except FileNotFoundError:
        pass
    test = cargar_particion(dir_secuencias, "test")

    sujetos = np.asarray(pool["sujeto"], dtype=str)
    m_fit, m_es = _separar_early_stop(sujetos, semilla)
    idx = np.arange(len(sujetos))
    base_cfg = ConfigHibrida(semilla=semilla)
    cfg = dimensionar_para(len(set(sujetos[m_fit])), base=base_cfg)
    if contar_parametros(cfg) > contar_parametros(base_cfg):
        cfg = base_cfg
    red = RedHibrida(cfg)
    red.fit(
        _subconjunto(pool, _mascara(len(sujetos), idx[m_fit])),
        _subconjunto(pool, _mascara(len(sujetos), idx[m_es])),
    )

    meta_cols = [c for c in COLUMNAS_META if c in abt.columns]
    meta = (
        abt.assign(subject_id=abt["subject_id"].astype(str))
        .groupby("subject_id")[meta_cols]
        .first()
        .reset_index()
    )
    test_df = pd.DataFrame(
        {
            "subject_id": np.asarray(test["sujeto"], dtype=str),
            "win_index": np.asarray(test.get("win_index", np.full(len(test["y_sbp"]), -1))),
            "split": "test",
            target: np.asarray(test["y_sbp"], dtype=float),
        }
    ).merge(meta, on="subject_id", how="left")
    dev_y = np.asarray(pool["y_sbp"], dtype=float)
    hashes = {
        "dev_data_hash": sha256_datos(
            pd.DataFrame({"s": sujetos, "y": dev_y})
        ),
        "test_data_hash": sha256_datos(test_df[["subject_id", target]]),
    }
    pred_test = red.predict(test)
    pred_dum = np.full(len(test_df), float(dev_y.mean()))
    cert = _certificado(
        "5_red_hibrida",
        pd.Series(sujetos),
        len(sujetos),
        test_df,
        target,
        pred_test,
        pred_dum,
        hashes,
    )
    cert["config_hibrida"] = asdict(cfg)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ruta_pred = out_dir / "predicciones_test.csv"
        tabla_predicciones(test_df, pred_test, "5_red_hibrida", target).to_csv(
            ruta_pred, index=False
        )
        dir_modelo = out_dir / "modelo_final"
        dir_modelo.mkdir(parents=True, exist_ok=True)
        ruta_pesos = dir_modelo / "hibrida_pesos.pt"
        torch.save(red._modelo.state_dict(), ruta_pesos)
        (dir_modelo / "config_hibrida.json").write_text(
            json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        np.savez(dir_modelo / "estadisticos_hibrida.npz", **red._est)
        cert["sha256_predicciones_test"] = sha256_archivo(ruta_pred)
        cert["sha256_modelo"] = sha256_archivo(ruta_pesos)
        cert["artefactos"] = {
            "predicciones_test": ruta_pred.name,
            "modelo": str(ruta_pesos.relative_to(out_dir)),
        }
    return cert


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FASE 3 - Paso 9: Evaluación única en Test congelado.")
    p.add_argument("--abt-dir", type=Path, default=None)
    p.add_argument(
        "--out-base",
        type=Path,
        default=None,
        help="carpeta de resultados de la Fase 3 (por defecto la de ConfigFase3)",
    )
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument(
        "--secuencias",
        type=Path,
        default=Path("data/processed/secuencias"),
        help="secuencias de latidos (solo si la escalera eligió la red híbrida)",
    )
    p.add_argument(
        "--forzar-reevaluacion",
        action="store_true",
        help="re-evaluar test aunque ya exista test_final.json (solo justificado y documentado)",
    )
    args = p.parse_args(argv)

    from src.modeling.abt import cargar_abt

    base = ConfigFase3()
    cfg = ConfigFase3(
        semilla=args.semilla,
        abt_dir=args.abt_dir or base.abt_dir,
        out_base=args.out_base or base.out_base,
    )

    out_file = cfg.out_base / "test_final.json"
    rastros = [out_file, cfg.out_base / "predicciones_test.csv", cfg.out_base / "modelo_final"]
    if any(r.exists() for r in rastros) and not args.forzar_reevaluacion:
        print(
            "ERROR R4: ya hay rastros de una evaluación de test "
            f"({', '.join(r.name for r in rastros if r.exists())}). "
            "Use --forzar-reevaluacion solo si es justificado y documentado."
        )
        return 2
    escalera = cfg.out_base / "escalera_modelos.json"
    if not escalera.exists():
        print("ERROR: no hay escalera_modelos.json; el modelo debe salir de la escalera.")
        return 2
    elegido = json.loads(escalera.read_text(encoding="utf-8")).get("modelo_seleccionado")
    if not elegido:
        print("ERROR: ningún escalón de la escalera cumplió los criterios; no se evalúa test.")
        return 2

    abt = cargar_abt(cfg.abt_dir)

    if normalizar_escalon(elegido) == "5_red_hibrida":
        cert = evaluar_test_hibrida(
            abt, args.secuencias, target=cfg.target, semilla=args.semilla, out_dir=cfg.out_base
        )
    else:
        cert = evaluar_test_congelado(
            abt,
            target=cfg.target,
            modelo_nombre=elegido,
            semilla=args.semilla,
            out_dir=cfg.out_base,
        )
    cert["sha256_config"] = hashlib.sha256(
        json.dumps(vars(args), sort_keys=True, default=str).encode()
    ).hexdigest()
    cert["escalera_sha256"] = hashlib.sha256(escalera.read_bytes()).hexdigest()
    cert["reevaluacion_forzada"] = bool(args.forzar_reevaluacion)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(cert, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(cert, indent=2, ensure_ascii=False))
    print(f"\n[cierre] Certificado final de evaluación guardado en {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
