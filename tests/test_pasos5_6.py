from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.modeling.validacion_cruzada import (
    ejecutar_puerta_control_d3,
    etiquetas_clasificacion,
)
from src.partitioning.balance_splits import (
    DesbalanceParticionError,
    generar_reporte_balance,
)


def _crear_splits_sinteticos(tmp_path: Path, desbalanceado: bool = False) -> Path:
    splits_dir = tmp_path / "splits"
    rng = np.random.default_rng(42)

    for part in ("train", "val", "test"):
        part_dir = splits_dir / part
        part_dir.mkdir(parents=True)
        n_pacs = 10 if part == "train" else 4
        for p in range(n_pacs):
            sid = f"SUBJ_{part}_{p:03d}"
            p_dir = part_dir / sid
            p_dir.mkdir()
            if desbalanceado and part == "val":
                pas_base = 95.0
            else:
                pas_base = 145.0 if p % 3 == 0 else 115.0

            filas = []
            for w in range(5):
                filas.append(
                    {
                        "subject_id": sid,
                        "source": "MIMIC" if p % 2 == 0 else "VitalDB",
                        "biological_sex": "M" if p % 2 == 0 else "F",
                        "age": 60.0,
                        "sbp_mmhg": pas_base + rng.normal(0, 3),
                        "dbp_mmhg": 75.0,
                        "feat_ecg_rms": 0.2,
                        "feat_pat_pico_media_ms": 250.0,
                    }
                )
            pd.DataFrame(filas).to_csv(p_dir / "ventanas.csv", index=False)
    return splits_dir


def test_balance_splits_detecta_particiones_balanceadas(tmp_path: Path) -> None:
    splits = _crear_splits_sinteticos(tmp_path, desbalanceado=False)
    out_json = tmp_path / "balance.json"
    diag = generar_reporte_balance(splits, out_json, exigir_criterio=False)

    assert out_json.exists()
    assert diag["criterio_delta_pas_max_3mmhg"] is True
    assert diag["criterio_hipertension_min_20pct"] is True
    assert diag["balance_global_ok"] is True


def test_balance_splits_falla_con_desbalance(tmp_path: Path) -> None:
    splits = _crear_splits_sinteticos(tmp_path, desbalanceado=True)
    out_json = tmp_path / "balance.json"

    with pytest.raises(DesbalanceParticionError):
        generar_reporte_balance(splits, out_json, exigir_criterio=True)


def test_etiquetas_clasificacion_reporta_ambos_umbrales() -> None:
    pas = np.array([115.0, 125.0, 132.0, 142.0])
    tareas = etiquetas_clasificacion(pas)

    assert "binaria" in tareas
    assert "binaria_130" in tareas
    assert "tres_clases" in tareas

    assert tareas["binaria"][2] == 0
    assert tareas["binaria_130"][2] == 1
    assert tareas["binaria"][3] == 1
    assert tareas["binaria_130"][3] == 1


def test_puerta_control_d3_ejecucion() -> None:
    rng = np.random.default_rng(123)
    filas = []
    for p in range(12):
        sid = f"SUBJ-{p:03d}"
        split = "val" if p < 3 else "train"
        pas = 105.0 + p * 6.0
        pat = 320.0 - 0.8 * pas
        for w in range(4):
            filas.append(
                {
                    "subject_id": sid,
                    "split": split,
                    "sbp_mmhg": pas + rng.normal(0, 1),
                    "feat_pat_pico_media_ms": pat + rng.normal(0, 2),
                    "feat_ecg_rms": 0.3,
                }
            )
    abt = pd.DataFrame(filas)
    d3 = ejecutar_puerta_control_d3(abt, n_pliegues=3, semilla=42)

    assert "mae_real_paciente" in d3
    assert "mae_barajado_paciente" in d3
    assert "mejora_vs_barajado_pct" in d3
    assert "supera_puerta" in d3
    assert d3["supera_puerta"] is True
    assert d3["veredicto"] == "CON_SENAL"
