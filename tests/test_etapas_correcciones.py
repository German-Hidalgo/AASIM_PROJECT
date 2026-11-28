from __future__ import annotations

import csv
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import synthetic_ecg as se

from src.ejecutar_fases import planificar
from src.features.signal_features import (
    cruces_por_cero,
    estadisticos_senal,
    extraer_ecg_ppg,
    filtrar_ppg,
    frecuencias_media_mediana,
    nombres_senal,
)
from src.modeling.curvas_aprendizaje import diagnosticar
from src.partitioning.organizar_splits import organizar, verificar_splits
from src.preprocessing.filters import (
    FilterConfig,
    FilterMode,
    NonCausalFilterError,
    apply_filter_chain,
)
from src.preprocessing.transformations import DataLeakageError
from src.sqi.quality_assessment import pan_tompkins_detector

FS = 125.0


def test_estadisticos_de_una_senoide() -> None:
    t = np.arange(1250) / FS
    x = 0.8 * np.sin(2 * np.pi * 5.0 * t)
    d = estadisticos_senal(x, FS, np.array([], dtype=np.int64), "ecg")
    assert d["feat_ecg_rms"] == pytest.approx(0.8 / np.sqrt(2), rel=0.01)
    assert d["feat_ecg_freq_media_hz"] == pytest.approx(5.0, abs=0.1)
    assert d["feat_ecg_freq_mediana_hz"] == pytest.approx(5.0, abs=0.3)
    assert d["feat_ecg_cruces_cero_por_s"] == pytest.approx(10.0, abs=0.3)
    assert d["feat_ecg_curtosis"] == pytest.approx(1.5, abs=0.02)
    assert np.isnan(d["feat_ecg_picos_lpm"])


def test_frecuencia_mediana_menor_que_media_con_cola_alta() -> None:
    t = np.arange(1250) / FS
    x = np.sin(2 * np.pi * 2 * t) + 0.3 * np.sin(2 * np.pi * 20 * t)
    media, mediana = frecuencias_media_mediana(x, FS, (0.5, 40.0))
    assert mediana == pytest.approx(2.0, abs=0.3)
    assert media > mediana


def test_cruces_por_cero_cuenta_cambios_de_signo() -> None:
    assert cruces_por_cero(np.array([1.0, -1.0, 1.0, -1.0])) == 3


def _ecg_ppg_sinteticos(pat_ms: float, seed: int = 3):
    rec = se.make_ecg(10.0, FS, 72.0, seed=seed)
    ecg = apply_filter_chain(rec.ecg_mv, FilterConfig(FS)).signal
    r = pan_tompkins_detector(ecg, FS)
    t = np.arange(1250) / FS
    ppg = sum(
        np.exp(-0.5 * ((t - ri / FS - pat_ms / 1e3) / 0.07) ** 2) for ri in rec.r_peaks
    )
    return ecg, 3.0 + ppg, r


@pytest.mark.parametrize("pat_ms", [650.0, 730.0])
def test_pat_recupera_el_retardo_simulado(pat_ms: float) -> None:
    ecg, ppg, r = _ecg_ppg_sinteticos(pat_ms)
    feats, picos = extraer_ecg_ppg(ecg, ppg, FS, r)
    assert feats["feat_pat_pie_media_ms"] == pytest.approx(pat_ms - 70.0, abs=20.0)
    assert feats["feat_pat_valida"] == 1.0
    assert feats["feat_pat_n_latidos"] >= 8
    assert feats["feat_ppg_picos_lpm"] == pytest.approx(72.0, abs=4.0)
    assert picos.size >= 9


def test_sin_ppg_las_columnas_existen_y_quedan_en_nan() -> None:
    ecg, _, r = _ecg_ppg_sinteticos(700.0)
    feats, _ = extraer_ecg_ppg(ecg, None, FS, r)
    assert list(feats) == nombres_senal()
    assert np.isfinite(feats["feat_ecg_rms"])
    assert all(
        np.isnan(v)
        for k, v in feats.items()
        if k.startswith(("feat_ppg", "feat_pat_pie"))
    )
    assert feats["feat_pat_valida"] == 0.0


def test_filtro_ppg_rechaza_fase_cero() -> None:
    with pytest.raises(NonCausalFilterError):
        filtrar_ppg(np.ones(1250), FS, mode=FilterMode.ZERO_PHASE)


def test_muestreador_lee_ppg_y_guarda_senales(tmp_path) -> None:
    pytest.importorskip("h5py")
    import synthetic_pulsedb as sp

    from src.ingestion import pulsedb_sample as ps

    sp.escribir_sujeto(tmp_path / "p1.mat", 6, seed=1, retardo_equipo_ms=450.0)
    fila = pd.Series(
        {
            "subject_id": "SUBJ-00001",
            "source": "MIMIC",
            "biological_sex": "M",
            "Subj_Age": 50.0,
        }
    )
    encabezado = ps.columnas_salida()
    with open(tmp_path / "v.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(encabezado)
        n = ps.procesar_sujeto(
            tmp_path / "p1.mat",
            fila,
            5,
            np.random.default_rng(0),
            w,
            encabezado[len(ps.COLUMNAS_BASE) :],
            tmp_path / "npy",
            tmp_path / "senales",
        )
    d = pd.read_csv(tmp_path / "v.csv")
    assert n == 5 and len(d) == 5
    assert (d["ppg_disponible"] == 1).all()
    assert d["ppg_f1_vs_pulsedb"].min() > 0.9
    assert np.corrcoef(d["feat_pat_pie_media_ms"], d["sbp_mmhg"])[0, 1] < -0.7
    z = np.load(tmp_path / "senales" / "SUBJ-00001.npz")
    assert z["ecg"].shape == (5, 1250) and z["ppg"].shape == (5, 1250)


def _muestra_y_manifiesto(tmp_path, sujetos_extra: tuple[str, ...] = ()):
    muestra = tmp_path / "muestra"
    (muestra / "senales").mkdir(parents=True)
    particion = tmp_path / "particion"
    particion.mkdir()
    asign = {
        "train": ["SUBJ-00001", "SUBJ-00002", "SUBJ-00003"],
        "val": ["SUBJ-00004"],
        "test": ["SUBJ-00005"],
    }
    filas = []
    for ids in asign.values():
        for s in ids:
            for w in range(3):
                filas.append(
                    {
                        "subject_id": s,
                        "win_index": w,
                        "sbp_mmhg": 120.0 + w,
                        "quality_flag": 0,
                        "feat_x": float(w),
                    }
                )
            np.savez(muestra / "senales" / f"{s}.npz", ecg=np.zeros((3, 10)))
    for s in sujetos_extra:
        filas.append(
            {
                "subject_id": s,
                "win_index": 0,
                "sbp_mmhg": 110.0,
                "quality_flag": 0,
                "feat_x": 0.0,
            }
        )
    pd.DataFrame(filas).to_csv(muestra / "ventanas.csv", index=False)
    (particion / "manifiesto_patient_wise.json").write_text(
        json.dumps(
            {"seed": 1, "ratios": [0.6, 0.2, 0.2], "salt": "x", "partitions": asign}
        )
    )
    return muestra, particion


def test_carpetas_por_paciente_aisladas(tmp_path) -> None:
    muestra, particion = _muestra_y_manifiesto(tmp_path)
    out = tmp_path / "splits"
    indice = organizar(muestra, particion, out)
    assert indice["resumen"]["train"]["n_pacientes"] == 3
    assert (out / "train" / "SUBJ-00001" / "ventanas.csv").exists()
    assert (out / "test" / "SUBJ-00005" / "senales.npz").exists()
    cert = json.loads((out / "certificado_carpetas.json").read_text())
    assert set(cert["intersecciones_pacientes"].values()) == {0}


def test_paciente_en_dos_carpetas_es_detectado(tmp_path) -> None:
    muestra, particion = _muestra_y_manifiesto(tmp_path)
    out = tmp_path / "splits"
    organizar(muestra, particion, out)
    shutil.copytree(out / "train" / "SUBJ-00001", out / "test" / "SUBJ-00001")
    with pytest.raises(DataLeakageError, match="train y en test"):
        verificar_splits(out, particion)


def test_paciente_sin_particion_detiene_la_organizacion(tmp_path) -> None:
    muestra, particion = _muestra_y_manifiesto(tmp_path, sujetos_extra=("SUBJ-09999",))
    with pytest.raises(DataLeakageError, match="no están en el manifiesto"):
        organizar(muestra, particion, tmp_path / "splits")


def test_reorganizar_borra_pacientes_de_corridas_previas(tmp_path) -> None:
    muestra, particion = _muestra_y_manifiesto(tmp_path)
    out = tmp_path / "splits"
    (out / "val" / "SUBJ-00001").mkdir(parents=True)
    organizar(muestra, particion, out)
    assert not (out / "val" / "SUBJ-00001").exists()


def test_abt_toma_la_particion_de_la_carpeta(tmp_path) -> None:
    from src.modeling.abt import cargar_abt, construir_abt

    muestra, particion = _muestra_y_manifiesto(tmp_path)
    (particion / "certificado_patient_wise.json").write_text("{}")
    out = tmp_path / "splits"
    organizar(muestra, particion, out)
    construir_abt(muestra, particion, tmp_path / "abt", splits_dir=out)
    abt = cargar_abt(tmp_path / "abt")
    assert abt.groupby("subject_id")["split"].nunique().max() == 1
    assert set(abt.loc[abt["subject_id"] == "SUBJ-00004", "split"]) == {"val"}


def test_planificar_solo_la_fase_pedida() -> None:
    plan = planificar([3], None)
    assert {p.fase for p in plan} == {3}
    assert [p.nombre for p in plan][:2] == ["verificar_carpetas", "abt"]


def test_planificar_pasos_concretos_y_orden_de_fases() -> None:
    plan = planificar([3, 2], {"carpetas", "curvas"})
    assert [(p.fase, p.nombre) for p in plan] == [(2, "carpetas"), (3, "curvas")]


def test_planificar_rechaza_fases_y_pasos_inexistentes() -> None:
    with pytest.raises(ValueError, match="Fase"):
        planificar([9], None)
    with pytest.raises(ValueError, match="no existen"):
        planificar([1], {"curvas"})


def test_diagnostico_sobreajuste_tardio() -> None:
    tr = np.linspace(15, 2, 100)
    va = np.concatenate([np.linspace(15, 8, 30), np.linspace(8, 14, 70)])
    d = diagnosticar(tr, va, mae_dummy_val=16, mae_dummy_train=15)
    assert d["estado"] == "sobreajuste_tardio"
    assert d["mejor_punto"] == 30


def test_diagnostico_sin_generalizacion_y_ajuste_adecuado() -> None:
    tr = np.linspace(15, 2, 50)
    d = diagnosticar(tr, np.linspace(16.5, 25, 50), 16.3, 15)
    assert d["estado"] == "sobreajuste_sin_generalizacion"
    d = diagnosticar(np.linspace(15, 6, 50), np.linspace(16, 7, 50), 16, 15)
    assert d["estado"] == "ajuste_adecuado"


def _datos_lineales(n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    y = 120 + 10 * X[:, 0] - 5 * X[:, 1] + rng.normal(0, 2, n)
    return X, y


def test_curva_lightgbm_registra_cada_iteracion() -> None:
    pytest.importorskip("lightgbm")
    from src.modeling.curvas_aprendizaje import curva_lightgbm

    X, y = _datos_lineales()
    h = curva_lightgbm(X[:200], y[:200], X[200:], y[200:], n_arboles=50)
    assert len(h) == 50
    assert h["mae_train"].iloc[-1] < h["mae_train"].iloc[0]


def test_mlp_normaliza_objetivo_y_guarda_historial() -> None:
    pytest.importorskip("torch")
    from src.modeling.advanced import MlpTorch

    X, y = _datos_lineales()
    m = MlpTorch(epocas=40, semilla=1).fit(
        X[:200], y[:200], X_val=X[200:], y_val=y[200:]
    )
    assert len(m.historial_) == 40
    assert {"mae_train", "mae_val", "perdida_val"} <= set(m.historial_[0])
    mae = float(np.mean(np.abs(m.predict(X[200:]) - y[200:])))
    assert mae < 0.5 * float(np.mean(np.abs(y[200:] - y[:200].mean())))


def test_mlp_parada_temprana_restaura_la_mejor_epoca() -> None:
    pytest.importorskip("torch")
    from src.modeling.advanced import MlpTorch

    X, y = _datos_lineales(120)
    m = MlpTorch(epocas=300, paciencia=5, semilla=1, capas=(128, 128), peso_decay=0.0)
    m.fit(X[:60], y[:60], X_val=X[60:], y_val=y[60:])
    assert m.mejor_epoca_ is not None
    assert len(m.historial_) < 300
