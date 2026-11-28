from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.config_fase4 import ConfigFase4
from src.modeling.config import ConfigFase3

COLUMNAS_FEAT = (
    "feat_pat_pico_media_ms",
    "feat_pat_pendiente_media_ms",
    "feat_ecg_picos_lpm",
    "feat_ppg_curtosis",
    "feat_ecg_rms",
)


def abt_sintetica(
    n_train: int = 40, n_val: int = 15, n_test: int = 15, ventanas: int = 8, semilla: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    filas = []
    k = 0
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for _ in range(n):
            sid = f"SUBJ-{k:05d}"
            k += 1
            pas_base = rng.uniform(100, 175)
            sexo = "M" if rng.random() < 0.5 else "F"
            fuente = "MIMIC" if rng.random() < 0.5 else "VitalDB"
            edad = float(rng.uniform(25, 85))
            for w in range(ventanas):
                pas = pas_base + rng.normal(0, 5)
                pat = 300 - 0.6 * pas + rng.normal(0, 4)
                filas.append(
                    {
                        "subject_id": sid,
                        "split": split,
                        "win_index": w,
                        "source": fuente,
                        "biological_sex": sexo,
                        "age": edad,
                        "sbp_mmhg": pas,
                        "quality_flag": 0,
                        "label_reason_code": 0,
                        "feat_pat_pico_media_ms": pat,
                        "feat_pat_pendiente_media_ms": pat - 40 + rng.normal(0, 3),
                        "feat_ecg_picos_lpm": 75 + rng.normal(0, 6),
                        "feat_ppg_curtosis": rng.normal(2, 0.5),
                        "feat_ecg_rms": 0.2 + rng.normal(0, 0.02),
                        "bsqi": 0.95,
                        "ksqi": 8.0,
                        "psqi": 0.7,
                    }
                )
    return pd.DataFrame(filas)


def predicciones_sinteticas(
    n_pacientes: int = 120,
    ventanas: int = 6,
    efecto_paciente: float = 8.0,
    ruido: float = 4.0,
    n_pliegues: int = 5,
    escalon: str = "3_ridge_nucleo",
    split: str = "val",
    semilla: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    filas = []
    for p in range(n_pacientes):
        sid = f"SUBJ-{p:05d}"
        y_base = rng.uniform(100, 175)
        u = rng.normal(0, efecto_paciente)
        sexo = "M" if p % 2 else "F"
        fuente = "MIMIC" if p % 3 else "VitalDB"
        edad = 30 + (p * 7) % 55
        for w in range(ventanas):
            y = y_base + rng.normal(0, 5)
            filas.append(
                {
                    "subject_id": sid,
                    "win_index": w,
                    "split": split if split != "mixto" else ("val" if p % 4 == 0 else "train"),
                    "pliegue": p % n_pliegues,
                    "escalon": escalon,
                    "y_true": y,
                    "y_pred": y + u + rng.normal(0, ruido),
                    "source": fuente,
                    "biological_sex": sexo,
                    "age": float(edad),
                }
            )
    return pd.DataFrame(filas)


def config_tmp(tmp_path: Path, n_bootstrap: int = 30) -> ConfigFase4:
    f3 = ConfigFase3(
        out_base=tmp_path / "fase3",
        figura_dir=tmp_path / "fase3" / "figuras",
        log_dir=tmp_path / "registros",
        abt_dir=tmp_path / "abt",
        particion_dir=tmp_path / "particion",
    )
    f4 = tmp_path / "fase4"
    return ConfigFase4(
        fase3=f3,
        fase3_v2_dir=tmp_path / "fase3_v2",
        out_dir=f4,
        figura_dir=f4 / "figuras",
        tabla_dir=f4 / "tablas",
        modelos_dir=tmp_path / "modelos",
        costos=tmp_path / "costos.json",
        splits_dir=tmp_path / "splits",
        n_bootstrap=n_bootstrap,
    )


def escribir_entradas(cfg: ConfigFase4, oof: pd.DataFrame, test: pd.DataFrame | None = None,
                      escalon: str = "3_ridge_nucleo") -> None:
    cfg.fase3.out_base.mkdir(parents=True, exist_ok=True)
    cfg.fase3_v2_dir.mkdir(parents=True, exist_ok=True)
    dummy = oof.copy()
    dummy["escalon"] = "1_dummy"
    dummy["y_pred"] = oof["y_true"].mean()
    pd.concat([dummy, oof], ignore_index=True).to_csv(cfg.oof, index=False)
    if test is not None:
        test.drop(columns=["pliegue"], errors="ignore").to_csv(cfg.test, index=False)
    (cfg.escalera).write_text(
        json.dumps({"modelo_seleccionado": escalon, "semilla": 42, "n_pliegues": 5,
                    "escalera": [{"id": escalon, "mae_val_paciente_por_pliegue": [8.0, 8.5, 7.9, 8.2, 8.1],
                                  "mae_val_paciente": 8.1}]}),
        encoding="utf-8",
    )


def escribir_abt(cfg: ConfigFase4, abt: pd.DataFrame) -> None:
    import hashlib

    cfg.fase3.abt_dir.mkdir(parents=True, exist_ok=True)
    archivo = cfg.fase3.abt_dir / "abt.csv"
    abt.to_csv(archivo, index=False)
    h = hashlib.sha256(archivo.read_bytes()).hexdigest()
    (cfg.fase3.abt_dir / "abt_manifest.json").write_text(
        json.dumps({"version": "9.9.9", "archivo": "abt.csv", "sha256": h}), encoding="utf-8"
    )
