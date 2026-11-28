from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest

from src.ingestion.plan_muestreo import (
    ESTRATOS,
    PARTICIONES,
    plan_por_particion,
    repartir,
    resumen_plan,
)


def _catalogo(n_por_fuente: int = 700, frac_hiper: float = 0.15, seed: int = 0):
    rng = np.random.default_rng(seed)
    filas, asign = [], {}
    k = 0
    for fuente in ("MIMIC", "VitalDB"):
        for _ in range(n_por_fuente):
            k += 1
            sid = f"SUBJ-{k:05d}"
            hiper = rng.random() < frac_hiper
            sbp = rng.uniform(140, 185) if hiper else rng.normal(115, 12)
            filas.append(
                {
                    "subject_id": sid,
                    "source": fuente,
                    "biological_sex": "F",
                    "Subj_Age": 60.0,
                    "sbp_mediana": float(np.clip(sbp, 75, 139.9) if not hiper else sbp),
                    "n_segments": int(rng.integers(5, 500)),
                }
            )
            asign[sid] = rng.choice(PARTICIONES, p=[0.70, 0.15, 0.15])
    return pd.DataFrame(filas), asign


def test_repartir_respeta_el_total() -> None:
    assert repartir(250, np.array([0.7, 0.15, 0.15])).tolist() == [175, 38, 37]
    assert repartir(7, np.array([1, 1, 1])).sum() == 7
    assert repartir(5, np.zeros(3)).sum() == 5


def test_plan_respeta_particion_y_proporciones() -> None:
    suj, asign = _catalogo()
    plan, faltantes = plan_por_particion(suj, asign, 200, semilla=1)
    assert not faltantes
    assert len(plan) == 400 and plan["subject_id"].is_unique
    assert (plan["particion"] == plan["subject_id"].map(asign)).all()
    for fuente in ("MIMIC", "VitalDB"):
        n = plan[plan["source"] == fuente]["particion"].value_counts()
        assert (n["train"], n["val"], n["test"]) == (140, 30, 30)


def test_plan_sobremuestrea_hipertensos_y_equilibra_la_pas() -> None:
    suj, asign = _catalogo(n_por_fuente=1500, frac_hiper=0.15)
    plan, faltantes = plan_por_particion(
        suj, asign, 400, semilla=2, frac_hipertensos=0.30
    )
    assert not faltantes
    res = resumen_plan(plan)
    for p in PARTICIONES:
        assert res["por_particion"][p]["pct_pas_140"] == pytest.approx(30.0, abs=4.0)
    assert all(res["cumple"].values()), res
    assert res["n_hipertensos"] >= 0.28 * len(plan)


def test_plan_es_reproducible_y_depende_de_la_semilla() -> None:
    suj, asign = _catalogo()
    a, _ = plan_por_particion(suj, asign, 100, semilla=5)
    b, _ = plan_por_particion(suj, asign, 100, semilla=5)
    c, _ = plan_por_particion(suj, asign, 100, semilla=6)
    assert a["subject_id"].tolist() == b["subject_id"].tolist()
    assert set(a["subject_id"]) != set(c["subject_id"])


def test_prefijo_del_plan_queda_repartido() -> None:
    suj, asign = _catalogo()
    plan, _ = plan_por_particion(suj, asign, 200, semilla=3)
    prefijo = plan.iloc[:80]
    frac = prefijo["particion"].value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.70, abs=0.08)
    assert frac["val"] == pytest.approx(0.15, abs=0.08)
    assert prefijo["source"].value_counts(normalize=True).min() >= 0.4


def test_faltan_hipertensos_se_reporta_y_se_completa_con_el_vecino() -> None:
    suj, asign = _catalogo(n_por_fuente=300, frac_hiper=0.02)
    plan, faltantes = plan_por_particion(suj, asign, 200, semilla=4)
    assert any(f["grupo"] == "hipertensos" for f in faltantes)
    disponibles = suj.assign(particion=suj["subject_id"].map(asign))
    disp = disponibles[disponibles["sbp_mediana"] >= 140]
    assert (plan["sbp_mediana"] >= 140).sum() == len(disp)


def test_min_segmentos_excluye_pacientes_con_pocas_ventanas() -> None:
    suj, asign = _catalogo()
    plan, _ = plan_por_particion(suj, asign, 100, semilla=1, min_segmentos=20)
    elegidos = suj.set_index("subject_id").loc[plan["subject_id"], "n_segments"]
    assert (elegidos >= 20).all()


def test_resumen_detecta_particiones_desbalanceadas() -> None:
    plan = pd.DataFrame(
        {
            "subject_id": [f"S{i}" for i in range(30)],
            "source": ["MIMIC"] * 30,
            "particion": ["train"] * 20 + ["val"] * 5 + ["test"] * 5,
            "sbp_mediana": [117.0] * 20 + [105.0] * 5 + [132.0] * 5,
        }
    )
    plan["estrato"] = pd.cut(
        plan["sbp_mediana"], [0, 100, 120, 140, 160, np.inf], labels=ESTRATOS
    ).astype(str)
    res = resumen_plan(plan)
    assert not res["cumple"]["pas_media_val_test_a_<=_3_mmHg"]
    assert not res["cumple"]["hipertensos_>=_20pct_por_particion"]


def test_muestreador_se_detiene_al_reunir_k_ventanas_utiles(tmp_path) -> None:
    pytest.importorskip("h5py")
    import synthetic_pulsedb as sp

    from src.ingestion import pulsedb_sample as ps

    sp.escribir_sujeto(tmp_path / "p1.mat", 12, seed=1)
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
            4,
            np.random.default_rng(0),
            w,
            encabezado[len(ps.COLUMNAS_BASE) :],
            tmp_path / "npy",
            tmp_path / "senales",
            factor_intentos=3,
        )
    d = pd.read_csv(tmp_path / "v.csv")
    utiles = ((d["quality_flag"] == 0) & (d["label_reason_code"] == 0)).sum()
    assert utiles == 4
    assert n == len(d) <= 12
    assert d["win_index"].is_monotonic_increasing


def test_con_500_pacientes_hay_al_menos_150_hipertensos_y_250_en_train() -> None:
    suj, asign = _catalogo(n_por_fuente=1500, frac_hiper=0.15)
    plan, faltantes = plan_por_particion(suj, asign, 250, semilla=7)
    assert not faltantes
    res = resumen_plan(plan)
    assert res["n_pacientes"] == 500
    assert res["n_hipertensos"] >= 150
    assert res["por_particion"]["train"]["n_pacientes"] >= 250
    assert res["cumple"]["hipertensos_>=_150"]
    assert res["cumple"]["train_>=_250_pacientes"]


def test_resumen_avisa_si_faltan_pacientes_en_train_o_hipertensos() -> None:
    suj, asign = _catalogo(n_por_fuente=1500, frac_hiper=0.15)
    plan, _ = plan_por_particion(suj, asign, 100, semilla=7)
    res = resumen_plan(plan)
    assert not res["cumple"]["train_>=_250_pacientes"]
    assert not res["cumple"]["hipertensos_>=_150"]
