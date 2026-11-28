from __future__ import annotations

import numpy as np
import pandas as pd

from src.modeling.cierre_test import evaluar_test_congelado, sha256_datos


def _generar_abt_con_splits(n_train: int = 8, n_val: int = 3, n_test: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    filas = []

    def _crear_filas(n, split):
        for p in range(n):
            sid = f"SUBJ_{split}_{p:03d}"
            pas = 110.0 + p * 8.0
            for w in range(5):
                filas.append(
                    {
                        "subject_id": sid,
                        "split": split,
                        "source": "MIMIC" if p % 2 == 0 else "VitalDB",
                        "biological_sex": "M" if p % 2 == 0 else "F",
                        "age": 50.0 + p * 3,
                        "sbp_mmhg": pas + rng.normal(0, 2),
                        "feat_pat_pico_media_ms": 280.0 - 0.5 * pas,
                        "feat_ecg_rms": 0.2,
                    }
                )

    _crear_filas(n_train, "train")
    _crear_filas(n_val, "val")
    _crear_filas(n_test, "test")
    return pd.DataFrame(filas)


def test_sha256_datos_determinismo() -> None:
    df1 = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    df2 = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert sha256_datos(df1) == sha256_datos(df2)


def test_evaluar_test_congelado_ejecucion() -> None:
    abt = _generar_abt_con_splits()
    cert = evaluar_test_congelado(
        abt, target="sbp_mmhg", modelo_nombre="ridge_nucleo", semilla=42
    )

    assert cert["evaluacion_test_congelado_completada"] is True
    assert "declaracion_regulatoria" in cert
    assert "FASE EXPLORATORIA" in cert["declaracion_regulatoria"]
    assert "integridad_sha256" in cert
    assert "metricas_modelo_test" in cert
    assert "metricas_dummy_test" in cert
    assert "analisis_equidad" in cert
    assert "cocientes_disparidad" in cert
    assert cert["metricas_modelo_test"]["mae_por_paciente"] > 0.0


def _preparar_abt_y_escalera(tmp_path, abt: pd.DataFrame):
    import hashlib
    import json

    abt_dir = tmp_path / "abt"
    abt_dir.mkdir()
    abt = abt.assign(win_index=abt.groupby("subject_id").cumcount())
    abt.to_csv(abt_dir / "abt.csv", index=False)
    h = hashlib.sha256((abt_dir / "abt.csv").read_bytes()).hexdigest()
    (abt_dir / "abt_manifest.json").write_text(
        json.dumps({"version": "1.0.0", "archivo": "abt.csv", "sha256": h}), encoding="utf-8"
    )
    out_base = tmp_path / "fase3"
    out_base.mkdir()
    (out_base / "escalera_modelos.json").write_text(
        json.dumps({"modelo_seleccionado": "3_ridge_nucleo"}), encoding="utf-8"
    )
    return abt_dir, out_base


def test_cierre_guarda_predicciones_y_modelo(tmp_path) -> None:
    import joblib

    from src.modeling.cierre_test import sha256_archivo

    abt = _generar_abt_con_splits()
    cert = evaluar_test_congelado(
        abt, target="sbp_mmhg", modelo_nombre="3_ridge_nucleo", semilla=42, out_dir=tmp_path
    )
    pred = pd.read_csv(tmp_path / "predicciones_test.csv")
    assert len(pred) == int((abt["split"] == "test").sum())
    assert {"subject_id", "y_true", "y_pred", "escalon", "source", "biological_sex", "age"} <= set(pred.columns)
    art = joblib.load(tmp_path / "modelo_final" / "modelo.joblib")
    assert {"pipeline", "estimador", "columnas", "escalon", "semilla"} <= set(art)
    assert cert["sha256_predicciones_test"] == sha256_archivo(tmp_path / "predicciones_test.csv")
    assert cert["sha256_modelo"] == sha256_archivo(tmp_path / "modelo_final" / "modelo.joblib")


def test_main_cierre_segunda_llamada_bloqueada_por_r4(tmp_path) -> None:
    from src.modeling.cierre_test import main

    abt_dir, out_base = _preparar_abt_y_escalera(tmp_path, _generar_abt_con_splits())
    args = ["--abt-dir", str(abt_dir), "--out-base", str(out_base)]
    assert main(args) == 0
    assert (out_base / "test_final.json").is_file()
    assert (out_base / "predicciones_test.csv").is_file()
    assert (out_base / "modelo_final" / "modelo.joblib").is_file()
    assert main(args) == 2


def test_main_cierre_sin_escalera_falla(tmp_path) -> None:
    from src.modeling.cierre_test import main

    abt_dir, out_base = _preparar_abt_y_escalera(tmp_path, _generar_abt_con_splits())
    (out_base / "escalera_modelos.json").unlink()
    assert main(["--abt-dir", str(abt_dir), "--out-base", str(out_base)]) == 2


def test_main_cierre_bloquea_si_hay_rastros_sin_certificado(tmp_path) -> None:
    from src.modeling.cierre_test import main

    abt_dir, out_base = _preparar_abt_y_escalera(tmp_path, _generar_abt_con_splits())
    (out_base / "predicciones_test.csv").write_text("subject_id\n", encoding="utf-8")
    assert main(["--abt-dir", str(abt_dir), "--out-base", str(out_base)]) == 2
    assert not (out_base / "test_final.json").exists()
