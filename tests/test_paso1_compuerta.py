from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import synthetic_ecg as se

from src.preprocessing.filters import FilterConfig, apply_filter_chain
from src.reports.pulsedb_dqr_analysis import filtrar_para_psd
from src.sqi.auditar_compuerta import (
    auditar,
    calcular_indices,
    cociente,
    diferencia,
    emparejar,
    reproduccion_umbrales,
    tasas_por_grupo,
)
from src.sqi.quality_assessment import (
    PSQI_DEN_BAND_ANTERIOR,
    SQIThresholds,
    assess_window,
    compute_psqi,
    umbrales_anteriores,
)

FS = 125.0
N = int(10 * FS)


def _filtrada(x: np.ndarray) -> np.ndarray:
    return apply_filter_chain(x, FilterConfig(FS)).signal


def _ecg_limpio(seed: int, hr: float = 70.0) -> np.ndarray:
    rec = se.make_ecg(10.0, FS, hr, seed=seed)
    return se.contaminate(rec.ecg_mv, FS, seed=seed, mains_hz=60.0)


def test_psqi_usa_la_banda_clasica_por_defecto() -> None:
    th = SQIThresholds()
    assert th.psqi_den_band == (5.0, 40.0)
    assert th.psqi_min == pytest.approx(0.50)
    ant = umbrales_anteriores()
    assert ant.psqi_den_band == PSQI_DEN_BAND_ANTERIOR == (1.0, 40.0)
    assert ant.psqi_min == pytest.approx(0.50)


def test_psqi_nuevo_nunca_es_menor_que_el_anterior() -> None:
    for seed in range(5):
        x = _filtrada(_ecg_limpio(seed))
        nuevo = compute_psqi(x, FS)
        viejo = compute_psqi(x, FS, den_band=PSQI_DEN_BAND_ANTERIOR)
        assert nuevo >= viejo - 1e-12


def test_onda_t_amplia_ya_no_tumba_el_psqi() -> None:
    rec = se.make_ecg(10.0, FS, 70.0, seed=4)
    t = np.arange(N) / FS
    onda_t = np.zeros(N)
    for r in rec.r_peaks / FS:
        onda_t += 0.9 * np.exp(-0.5 * ((t - (r + 0.27)) / 0.07) ** 2)
    x = _filtrada(rec.ecg_mv + onda_t)
    viejo = compute_psqi(x, FS, den_band=PSQI_DEN_BAND_ANTERIOR)
    nuevo = compute_psqi(x, FS)
    assert nuevo >= SQIThresholds().psqi_min
    assert nuevo > viejo


def test_ruido_incoherente_sigue_rechazado() -> None:
    rec = se.make_ecg(10.0, FS, 70.0, seed=1)
    q = assess_window(_filtrada(se.make_corrupted(rec.ecg_mv, FS)), FS)
    assert q.quality_flag == 1


def test_ecg_limpio_a_125_hz_pasa_la_compuerta_nueva() -> None:
    for seed in range(3):
        assert assess_window(_filtrada(_ecg_limpio(seed)), FS).quality_flag == 0


def test_filtrar_para_psd_quita_transitorio_y_deriva() -> None:
    crudas = np.vstack([_ecg_limpio(s) + 2.0 for s in range(3)])
    filtradas = filtrar_para_psd(crudas, FS)
    assert filtradas.shape == (3, N - int(FS))
    assert np.abs(filtradas.mean(axis=1)).max() < 0.25


def test_tasas_ponderadas_y_cociente() -> None:
    flags = np.array([1, 0, 0, 0, 1, 1])
    grupos = pd.Series(["a", "a", "a", "a", "b", "b"])
    pesos = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    t = tasas_por_grupo(flags, grupos, pesos, n_min=1)
    assert t["a"]["rechazo"] == pytest.approx(0.25)
    assert t["b"]["rechazo"] == pytest.approx(1.0)
    assert cociente(t) == pytest.approx(4.0)
    assert cociente(tasas_por_grupo(flags, grupos, pesos, n_min=3)) != cociente(t)


def _muestra_sintetica(carpeta: Path) -> tuple[int, int]:
    ant = SQIThresholds(psqi_min=0.40, psqi_den_band=PSQI_DEN_BAND_ANTERIOR)
    crudas = [_ecg_limpio(s) for s in range(6)]
    rec = se.make_ecg(10.0, FS, 70.0, seed=9)
    crudas += [se.make_corrupted(rec.ecg_mv, FS, seed=s) for s in range(3)]
    filas, acept, rech = [], [], []
    for j, x in enumerate(crudas):
        q = assess_window(_filtrada(x), FS, ant)
        filas.append(
            {
                "subject_id": "SUBJ-00001",
                "win_index": j,
                "sbp_mmhg": 150.0 if j % 2 else 115.0,
                "age": 70.0,
                "quality_flag": q.quality_flag,
                "failed_criteria": "|".join(q.failed_criteria),
                "psqi": q.psqi,
            }
        )
        (rech if q.quality_flag else acept).append(x)
    carpeta.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(carpeta / "ventanas.csv", index=False)
    (carpeta / "ventanas_npy").mkdir()
    if acept:
        np.save(carpeta / "ventanas_npy/SUBJ-00001_aceptadas.npy", np.stack(acept[:4]))
    if rech:
        np.save(carpeta / "ventanas_npy/SUBJ-00001_rechazadas.npy", np.stack(rech[:4]))
    return len(acept), len(rech)


def test_emparejar_verifica_y_pondera(tmp_path: Path) -> None:
    n_acept, n_rech = _muestra_sintetica(tmp_path / "muestra")
    assert n_acept and n_rech
    emp = emparejar(tmp_path / "muestra", FS)
    assert not emp.descartes
    assert len(emp.tabla) == min(4, n_acept) + min(4, n_rech)
    assert emp.tabla["peso"].sum() == pytest.approx(n_acept + n_rech)


def test_emparejar_descarta_si_el_csv_no_coincide(tmp_path: Path) -> None:
    _muestra_sintetica(tmp_path / "muestra")
    csv = tmp_path / "muestra" / "ventanas.csv"
    df = pd.read_csv(csv)
    df["psqi"] = df["psqi"] + 0.1
    df.to_csv(csv, index=False)
    emp = emparejar(tmp_path / "muestra", FS)
    assert emp.tabla.empty and emp.descartes


def test_auditar_escribe_salidas(tmp_path: Path) -> None:
    _muestra_sintetica(tmp_path / "muestra")
    out = tmp_path / "out"
    r = auditar(tmp_path / "muestra", out, FS)
    assert r["reproduccion_umbrales"][0]["coincidencia"] == pytest.approx(1.0)
    for nombre in (
        "auditoria_compuerta.json",
        "auditoria_compuerta.md",
        "rechazo_por_estrato_compuerta.png",
        "barrido_umbral_psqi.png",
        "ventanas_auditadas.csv",
    ):
        assert (out / nombre).exists()
    assert len(r["barrido_psqi"]) >= 5
    emp = emparejar(tmp_path / "muestra", FS)
    esperado = (emp.tabla["clase_guardada"] == "rechazadas").mean()
    assert r["anterior"]["rechazo_global_sin_ponderar"] == pytest.approx(
        esperado, abs=1e-4
    )
    detalle = pd.read_csv(out / "ventanas_auditadas.csv")
    assert len(detalle) == len(emp.tabla)
    assert {"psqi_anterior", "psqi_nuevo", "flag_guardado", "flag_nuevo"} <= set(
        detalle.columns
    )


def test_diferencia_entre_estratos_y_minimo_de_sujetos() -> None:
    flags = np.array([0] * 10 + [1, 1] + [0] * 8)
    grupos = pd.Series(["a"] * 10 + ["b"] * 10)
    pesos = np.ones(20)
    sujetos = pd.Series(["s1", "s2", "s3"] * 3 + ["s1"] + ["s4"] * 10)
    t = tasas_por_grupo(flags, grupos, pesos, n_min=5)
    assert diferencia(t) == pytest.approx(0.2)
    t2 = tasas_por_grupo(flags, grupos, pesos, sujetos, n_min=5, n_min_sujetos=3)
    assert t2["b"]["n_sujetos"] == 1 and not t2["b"]["entra_al_cociente"]
    assert np.isnan(diferencia(t2))


def test_rechazo_por_paciente_no_lo_domina_quien_tiene_mas_peso() -> None:
    flags = np.array([1, 0, 0])
    grupos = pd.Series(["x", "x", "x"])
    pesos = np.array([15.0, 1.0, 1.0])
    sujetos = pd.Series(["p1", "p2", "p3"])
    t = tasas_por_grupo(flags, grupos, pesos, sujetos, n_min=1, n_min_sujetos=1)
    assert t["x"]["rechazo"] == pytest.approx(15 / 17)
    assert t["x"]["rechazo_por_paciente"] == pytest.approx(1 / 3)


def test_reproduccion_encuentra_los_umbrales_de_la_muestra(tmp_path: Path) -> None:
    _muestra_sintetica(tmp_path / "muestra")
    emp = emparejar(tmp_path / "muestra", FS)
    idx = calcular_indices(emp.senales, FS)
    clase = (emp.tabla["clase_guardada"] == "rechazadas").to_numpy(int)
    mejor = reproduccion_umbrales(idx, clase)[0]
    assert mejor["coincidencia"] == pytest.approx(1.0)
