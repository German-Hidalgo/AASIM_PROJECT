from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import synthetic_pulsedb as sp

from src.features.signal_features import (
    DESCARTE_INICIAL_S,
    VENTANA_PAT_S,
    detectar_picos_ppg,
    emparejar_r_pie,
    filtrar_ppg,
    pies_ppg,
)
from src.preprocessing.filters import FilterConfig, apply_filter_chain
from src.serving.interfaz_web import (
    MSG_R4,
    MSG_REQUIERE_PAS,
    PacienteTestError,
    analizar_senales,
    construir_modelos,
    predecir_paciente,
    procesar_archivo,
)
from src.sqi.quality_assessment import pan_tompkins_detector

FS = 125.0


def _abt(n_pacientes: int = 30, ventanas: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    filas = []
    for p in range(n_pacientes):
        split = "train" if p < 18 else ("val" if p < 24 else "test")
        pas_base = 100.0 + 2.5 * p
        retardo = rng.uniform(500, 750)
        for w in range(ventanas):
            delta = rng.normal(0, 6)
            filas.append(
                {
                    "subject_id": f"SUBJ-{p:05d}",
                    "split": split,
                    "source": "MIMIC" if p % 2 else "VitalDB",
                    "biological_sex": "M" if p % 3 else "F",
                    "age": 40.0 + p,
                    "win_index": w,
                    "sbp_mmhg": pas_base + delta,
                    "feat_pat_pie_media_ms": retardo - 0.8 * delta + rng.normal(0, 2),
                    "feat_pat_pie_sd_ms": abs(rng.normal(8, 2)),
                    "feat_pat_n_latidos": float(rng.integers(8, 12)),
                    "feat_pat_valida": 1.0,
                    "feat_hrv_mean_nn_ms": 800 + rng.normal(0, 30),
                    "feat_ppg_curtosis": 3 + rng.normal(0, 0.3),
                    "feat_ppg_asimetria": rng.normal(0, 0.3),
                    "feat_demo_edad": 40.0 + p,
                    "feat_demo_sexo_m": 1.0 if p % 3 else 0.0,
                }
            )
    return pd.DataFrame(filas)


@pytest.fixture(scope="module")
def abt() -> pd.DataFrame:
    return _abt()


@pytest.fixture(scope="module")
def modelos(abt):
    return construir_modelos(abt, semilla=42)


def _paciente(abt: pd.DataFrame, split: str = "val") -> pd.DataFrame:
    sid = sorted(abt.loc[abt["split"] == split, "subject_id"].unique())[0]
    return abt[abt["subject_id"] == sid].sort_values("win_index").reset_index(drop=True)


def test_probabilidades_suman_1_e_intervalo_contiene_la_prediccion(abt, modelos) -> None:
    res = predecir_paciente(modelos, _paciente(abt))
    assert res["calibrado"]["disponible"]
    resultados = res["sin_calibrar"] + [r for r in res["calibrado"]["por_ventana"] if r]
    assert len(resultados) == 10 + 7
    for r in resultados:
        assert sum(r["probabilidades"].values()) == pytest.approx(1.0, abs=1e-9)
        lo, hi = r["intervalo_90"]
        assert lo <= r["pas"] <= hi
        assert len(r["contribuciones"]) <= 6
    for m in ("calibrado", "sin_calibrar"):
        inc = modelos.incertidumbre[m]
        assert inc["sigma"] > 0 and inc["q90"] > 0


def test_calibrado_sin_pas_no_inventa_valores(abt, modelos) -> None:
    pac = _paciente(abt).drop(columns=["sbp_mmhg"])
    res = predecir_paciente(modelos, pac)
    assert res["calibrado"] == {"disponible": False, "mensaje": MSG_REQUIERE_PAS}
    assert len(res["sin_calibrar"]) == len(pac)
    assert res["evaluacion_vivo"] is None
    con = predecir_paciente(modelos, pac, pas_manguito=125.0)
    assert con["calibrado"]["disponible"] and con["calibrado"]["pas_base"] == 125.0


def test_paciente_del_test_rechazado_r4(abt, modelos) -> None:
    pac = _paciente(abt, "test")
    with pytest.raises(PacienteTestError, match="R4"):
        predecir_paciente(modelos, pac)
    with pytest.raises(PacienteTestError) as exc:
        procesar_archivo(pac.to_csv(index=False).encode(), "test.csv", modelos)
    assert str(exc.value) == MSG_R4


def test_sin_calibrar_no_usa_la_pat_absoluta(modelos) -> None:
    cols = modelos.mod_pob.columnas
    assert "feat_pat_pie_media_ms" not in cols
    assert "feat_pat_n_latidos" not in cols
    assert {"feat_pat_pie_sd_ms", "feat_pat_valida"} <= set(cols)
    assert "delta_feat_pat_pie_media_ms" in modelos.cols_cal
    assert not any(c.startswith("delta_feat_demo_") for c in modelos.cols_cal)


def test_analisis_de_senales_coherente_con_emparejar_r_pie() -> None:
    v = sp.ventana_sintetica(np.random.default_rng(3), 250.0, 72.0, seed=9,
                             retardo_equipo_ms=450.0)
    a = analizar_senales(v["ecg"], v["ppg"], FS)
    ecg_f = apply_filter_chain(np.asarray(v["ecg"], float), FilterConfig(FS)).signal
    r = np.asarray(pan_tompkins_detector(ecg_f, FS), dtype=np.int64)
    ppg_f = filtrar_ppg(np.asarray(v["ppg"], float), FS)
    pies = pies_ppg(ppg_f, detectar_picos_ppg(ppg_f, FS), FS)
    esperados = emparejar_r_pie(r[r >= round(DESCARTE_INICIAL_S * FS)], pies, FS, VENTANA_PAT_S)
    assert [(p["r_idx"], p["pie_idx"]) for p in a["pares"]] == esperados
    assert a["pares"] and all(300 <= p["pat_ms"] <= 1200 for p in a["pares"])
    assert a["etiqueta_pat"] == "PAT R→pie (incluye el retardo del monitor)"
    assert a["pies"] and a["r"]


def test_procesar_csv_de_5_ventanas_con_evaluacion_en_vivo(abt, modelos) -> None:
    pac = _paciente(abt).head(5)
    res = procesar_archivo(pac.to_csv(index=False).encode(), "paciente.csv", modelos)
    assert res["n_ventanas"] == 5
    assert len(res["sin_calibrar"]) == 5
    assert res["calibrado"]["disponible"]
    assert sum(r is not None for r in res["calibrado"]["por_ventana"]) == 2
    vivo = res["evaluacion_vivo"]
    assert set(vivo) == {"calibrado", "sin_calibrar"}
    assert vivo["calibrado"]["n_ventanas"] == 2 and vivo["sin_calibrar"]["n_ventanas"] == 5
    assert 0 <= vivo["sin_calibrar"]["pct_categoria_correcta"] <= 1


def test_sin_edad_ni_sexo_avisa(abt, modelos) -> None:
    pac = _paciente(abt).drop(columns=["age", "biological_sex", "feat_demo_edad",
                                       "feat_demo_sexo_m"])
    res = predecir_paciente(modelos, pac)
    assert any("edad" in a for a in res["avisos"]) and any("sexo" in a for a in res["avisos"])
    res2 = predecir_paciente(modelos, pac, edad=60, sexo="F")
    assert not res2["avisos"]
