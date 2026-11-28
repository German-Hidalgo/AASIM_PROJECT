from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import synthetic_pulsedb as sp

from src.features.secuencias_latidos import (
    CARACTERISTICAS_LATIDO,
    construir_dataset,
    latidos_de_ventana,
)
from src.modeling.validacion_cruzada import (
    _metricas_clf,
    ejecutar_cv,
    etiquetas_clasificacion,
    mae_por_paciente,
    pesos_por_paciente,
    pliegues_por_paciente,
)

FS = 125.0
RNG = np.random.default_rng(7)


@pytest.mark.parametrize("pat_ms", [200.0, 280.0])
def test_secuencia_recupera_rr_y_pat(pat_ms: float) -> None:
    v = sp.ventana_sintetica(np.random.default_rng(1), pat_ms, hr_bpm=75.0, seed=11)
    sec = latidos_de_ventana(v["ecg"], v["ppg"])
    assert sec.shape[1] == len(CARACTERISTICAS_LATIDO)
    assert sec.shape[0] >= 9
    assert np.nanmedian(sec[:, 0]) == pytest.approx(60_000 / 75.0, rel=0.06)
    assert np.nanmedian(sec[:, 1]) == pytest.approx(pat_ms, abs=25.0)
    assert np.nanmedian(sec[:, 3]) > 0
    assert 0 < np.nanmedian(sec[:, 4]) <= 2.0


def test_secuencia_sin_ppg_deja_pat_en_nan() -> None:
    v = sp.ventana_sintetica(np.random.default_rng(2), 250.0, 70.0, seed=3)
    sec = latidos_de_ventana(v["ecg"], None)
    assert sec.shape[0] >= 8
    assert np.isfinite(sec[:, 0]).all()
    assert np.isnan(sec[:, 1:4]).all()


def _splits_sinteticos(tmp_path: Path, pacientes: dict[str, tuple[str, float]]) -> Path:
    splits = tmp_path / "splits"
    rng = np.random.default_rng(5)
    for i, (sujeto, (particion, pat_base)) in enumerate(pacientes.items()):
        carpeta = splits / particion / sujeto
        carpeta.mkdir(parents=True)
        ecgs, ppgs, sbp = [], [], []
        for j in range(8):
            pat = float(np.clip(pat_base + rng.normal(0, 10), 170, 330))
            v = sp.ventana_sintetica(rng, pat, hr_bpm=72.0, seed=100 * i + j)
            ecgs.append(v["ecg"].astype(np.float32))
            ppgs.append(v["ppg"].astype(np.float32))
            sbp.append(sp.pas_desde_pat(pat) + rng.normal(0, 2))
        np.savez(
            carpeta / "senales.npz",
            ecg=np.stack(ecgs),
            ppg=np.stack(ppgs),
            win_index=np.arange(8),
            sbp_mmhg=np.asarray(sbp),
            dbp_mmhg=0.6 * np.asarray(sbp),
            quality_flag=np.zeros(8, dtype=np.int64),
            fs=np.float64(FS),
        )
        pd.DataFrame({"subject_id": [sujeto] * 8, "win_index": range(8)}).to_csv(
            carpeta / "ventanas.csv", index=False
        )
    for particion in ("train", "val", "test"):
        (splits / particion).mkdir(exist_ok=True)
        sujetos = sorted(p for p, (sp_, _) in pacientes.items() if sp_ == particion)
        (splits / particion / "pacientes.txt").write_text(
            "".join(f"{s}\n" for s in sujetos)
        )
    return splits


def test_construir_dataset_secuencias(tmp_path: Path) -> None:
    pacientes = {
        "SUBJ-00001": ("train", 200.0),
        "SUBJ-00002": ("train", 290.0),
        "SUBJ-00003": ("val", 240.0),
        "SUBJ-00004": ("test", 260.0),
    }
    splits = _splits_sinteticos(tmp_path, pacientes)
    out = tmp_path / "secuencias"
    resumen = construir_dataset(splits, out)
    assert resumen["particiones"]["train"]["n_pacientes"] == 2
    assert resumen["particiones"]["train"]["pct_latidos_con_pat"] > 80
    with np.load(out / "train.npz") as z:
        assert z["x_latidos"].shape[0] == 16
        assert z["x_latidos"].shape[2] == len(CARACTERISTICAS_LATIDO)
        assert z["x_senal"].shape[1:] == (2, 1250)
        assert set(z["sujeto"]) == {"SUBJ-00001", "SUBJ-00002"}
        assert (z["mascara"].sum(axis=1) >= 2).all()


def test_construir_dataset_sin_senales_explica_b3(tmp_path: Path) -> None:
    splits = tmp_path / "splits"
    for i, particion in enumerate(("train", "val", "test"), start=1):
        carpeta = splits / particion / f"SUBJ-{i:05d}"
        carpeta.mkdir(parents=True)
        pd.DataFrame({"subject_id": [carpeta.name], "win_index": [0]}).to_csv(
            carpeta / "ventanas.csv", index=False
        )
    with pytest.raises(FileNotFoundError, match="B3"):
        construir_dataset(splits, tmp_path / "out")


def test_pliegues_no_parten_pacientes() -> None:
    sujetos = np.repeat([f"S{i:02d}" for i in range(25)], 4)
    estrato = {f"S{i:02d}": int(i < 8) for i in range(25)}
    pliegues = pliegues_por_paciente(sujetos, estrato, 10, semilla=3)
    assert len(pliegues) == 10
    vistos: set[str] = set()
    for tr, te in pliegues:
        s_tr, s_te = set(sujetos[tr]), set(sujetos[te])
        assert not s_tr & s_te
        vistos |= s_te
    assert vistos == set(sujetos)
    con_pos = sum(any(estrato[s] for s in set(sujetos[te])) for _, te in pliegues)
    assert con_pos >= 7


def test_pliegues_se_reducen_con_pocos_pacientes() -> None:
    sujetos = np.repeat(["A", "B", "C"], 5)
    pliegues = pliegues_por_paciente(sujetos, dict.fromkeys("ABC", 0), 10, 1)
    assert len(pliegues) == 3


def test_pesos_y_mae_por_paciente() -> None:
    sujetos = np.array(["A"] * 9 + ["B"])
    w = pesos_por_paciente(sujetos)
    assert w.sum() == pytest.approx(10.0)
    assert w[:9].sum() == pytest.approx(w[9])
    y = np.zeros(10)
    pred = np.array([1.0] * 9 + [11.0])
    assert mae_por_paciente(y, pred, sujetos) == pytest.approx(6.0)


def test_etiquetas_clasificacion() -> None:
    et = etiquetas_clasificacion(np.array([100.0, 125.0, 139.9, 140.0, 180.0]))
    assert list(et["binaria"]) == [0, 0, 0, 1, 1]
    assert list(et["tres_clases"]) == [
        "normotenso",
        "elevada",
        "elevada",
        "hipertensa",
        "hipertensa",
    ]


def test_metricas_clf_perfectas_y_auc_indefinido() -> None:
    y = np.array([0, 0, 1, 1])
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    m = _metricas_clf("binaria", y, y, proba, np.array([0, 1]))
    assert m["auc"] == m["f1"] == m["recall"] == m["precision"] == 1.0
    m2 = _metricas_clf("binaria", np.zeros(4, dtype=int), y, proba, np.array([0, 1]))
    assert np.isnan(m2["auc"])


def _abt_sintetica(n_pacientes: int = 20, separable: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    filas = []
    for i in range(n_pacientes):
        sujeto = f"SUBJ-{i:05d}"
        base = rng.uniform(100, 170)
        for w in range(6):
            sbp = base + rng.normal(0, 3)
            filas.append(
                {
                    "subject_id": sujeto,
                    "win_index": w,
                    "split": "train" if i % 2 else "val",
                    "sbp_mmhg": sbp,
                    "feat_a": (sbp if separable else rng.normal()) + rng.normal(0, 2),
                    "feat_b": rng.normal(),
                }
            )
    return pd.DataFrame(filas)


def test_cv_detecta_senal_cuando_existe(tmp_path: Path) -> None:
    res = ejecutar_cv(_abt_sintetica(separable=True), n_pliegues=5, semilla=2)
    resumen = {(f["tarea"], f["modelo"]): f for f in res["resumen"]["clasificacion"]}
    auc_lr = resumen[("binaria", "RegresionLogistica")]["auc_media"]
    assert auc_lr > 0.9
    reg = {f["modelo"]: f for f in res["resumen"]["regresion"]}
    assert reg["Ridge"]["mae_media"] < 0.5 * reg["Dummy-media"]["mae_media"]
    assert set(res["regresion"].columns) >= {
        "pliegue",
        "modelo",
        "mae",
        "rmse",
        "r_pearson",
        "mae_por_paciente",
    }
    assert set(res["clasificacion"].columns) >= {
        "tarea",
        "modelo",
        "auc",
        "precision",
        "recall",
        "f1",
        "exactitud",
        "exactitud_balanceada",
    }
    from src.modeling.validacion_cruzada import guardar_salidas

    guardar_salidas(res, tmp_path / "cv", tmp_path / "fig")
    assert (tmp_path / "cv" / "cv_resumen.json").exists()
    assert (tmp_path / "fig" / "cv_roc_media_binaria.png").exists()
    datos = json.loads((tmp_path / "cv" / "cv_resumen.json").read_text())
    assert datos["n_pliegues"] == 5


def test_reparto_65_estratificado() -> None:
    from src.modeling.red_hibrida import repartir_pacientes_65

    rng = np.random.default_rng(0)
    sujetos = np.repeat([f"S{i:02d}" for i in range(20)], 5)
    y = np.repeat(rng.uniform(100, 180, 20), 5)
    partes = repartir_pacientes_65(sujetos, y, semilla=4)
    suma = sum(sel.sum() for sel in partes.values())
    assert suma == len(sujetos)
    for a in partes.values():
        for b in partes.values():
            assert a is b or not (a & b).any()
    s_tr = set(sujetos[partes["entrena"]])
    assert len(s_tr) == 13
    assert s_tr.isdisjoint(sujetos[partes["valida"]])
    assert s_tr.isdisjoint(sujetos[partes["prueba"]])


def test_hibrida_aprende_la_relacion_sintetica(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from src.modeling.red_hibrida import ConfigHibrida, entrenar_con_curvas

    pacientes = {f"SUBJ-{i:05d}": ("train", 180.0 + 10.0 * i) for i in range(14)}
    splits = _splits_sinteticos(tmp_path, pacientes)
    out_sec = tmp_path / "secuencias"
    construir_dataset(splits, out_sec)
    cfg = ConfigHibrida(
        oculto_lstm=16,
        capas_lstm=1,
        canales_conv=(8, 16),
        dim_fusion=16,
        epocas=60,
        paciencia=15,
        lote=32,
        semilla=1,
    )
    resumen = entrenar_con_curvas(out_sec, tmp_path / "out", tmp_path / "fig", cfg)
    assert (tmp_path / "out" / "historial_hibrida.csv").exists()
    assert (tmp_path / "fig" / "curva_epocas_hibrida.png").exists()
    assert (tmp_path / "out" / "hibrida_pesos.pt").exists()
    mejor = resumen["metricas_mejor_epoca"]
    assert {"mae_train", "mae_val", "perdida_val"} <= set(mejor)
    assert mejor["mae_val"] < 0.7 * resumen["mae_dummy_val"]
    assert resumen["mejor_epoca"] <= resumen["epocas_corridas"]


def test_hibrida_parada_temprana_e_historial() -> None:
    pytest.importorskip("torch")
    from src.modeling.red_hibrida import (
        ConfigHibrida,
        RedHibrida,
        estadisticos_entrenamiento,
    )

    rng = np.random.default_rng(3)

    def lote(n_pac: int, desde: int = 0) -> dict[str, np.ndarray]:
        xs, sigs, ys, sujetos = [], [], [], []
        for i in range(n_pac):
            for _ in range(6):
                pat = rng.uniform(180, 320)
                x = np.zeros((12, 5), dtype=np.float32)
                x[:, 0] = rng.normal(800, 30, 12)
                x[:, 1] = pat + rng.normal(0, 5, 12)
                xs.append(x)
                sigs.append(rng.normal(0, 1, (2, 100)).astype(np.float32))
                ys.append(sp.pas_desde_pat(pat))
                sujetos.append(f"P{desde + i:03d}")
        return {
            "x_latidos": np.stack(xs),
            "mascara": np.ones((len(xs), 12), dtype=np.float32),
            "x_senal": np.stack(sigs),
            "y_sbp": np.asarray(ys),
            "sujeto": np.asarray(sujetos),
        }

    cfg = ConfigHibrida(
        oculto_lstm=8,
        capas_lstm=1,
        canales_conv=(4,),
        dim_fusion=8,
        epocas=200,
        paciencia=8,
        lote=32,
        semilla=2,
    )
    red = RedHibrida(cfg).fit(lote(8), lote(3, desde=100), verbose_cada=0)
    assert red.mejor_epoca_ is not None
    assert len(red.historial_) < 200
    est = estadisticos_entrenamiento(lote(2, desde=200))
    assert est["de_y"][0] > 0
    pred = red.predict(lote(2, desde=300))
    assert pred.shape == (12,)
    assert np.isfinite(pred).all()


def test_tamano_se_ajusta_al_numero_de_pacientes() -> None:
    from src.modeling.red_hibrida import (
        ConfigHibrida,
        contar_parametros,
        dimensionar_para,
    )

    grande = contar_parametros(ConfigHibrida())
    pequena = dimensionar_para(21)
    assert contar_parametros(pequena) < grande / 10
    assert contar_parametros(pequena) / 21 <= 50
    tamanos = [contar_parametros(dimensionar_para(n)) for n in (21, 60, 350, 2000)]
    assert tamanos == sorted(tamanos)
    assert contar_parametros(dimensionar_para(2000)) == grande


def test_criterio_paciencia_valida_el_nombre() -> None:
    from src.modeling.red_hibrida import _criterio_paciencia

    assert _criterio_paciencia("auc") == ("auc_val", -1.0)
    assert _criterio_paciencia("mae_paciente")[1] == 1.0
    with pytest.raises(ValueError, match="criterio_paciencia"):
        _criterio_paciencia("inventado")


def test_auc_hipertension_y_caso_indefinido() -> None:
    from src.modeling.red_hibrida import _auc_hipertension

    y = np.array([110.0, 120.0, 150.0, 160.0])
    assert _auc_hipertension(y, y, 140.0) == 1.0
    assert _auc_hipertension(y, -y, 140.0) == 0.0
    assert np.isnan(_auc_hipertension(np.full(4, 110.0), y, 140.0))


def test_diagnostico_detecta_capa_que_memoriza() -> None:
    from src.modeling.diagnostico_capas import diagnosticar

    filas = []
    for e in range(1, 21):
        filas.append(
            {
                "epoca": e,
                "capa": "memorizadora",
                "norma_pesos": 1.0 + 0.2 * e,
                "norma_gradiente": 0.5,
                "n_parametros": 1000,
            }
        )
        filas.append(
            {
                "epoca": e,
                "capa": "estable",
                "norma_pesos": 1.0,
                "norma_gradiente": 0.4,
                "n_parametros": 100,
            }
        )
        filas.append(
            {
                "epoca": e,
                "capa": "muerta",
                "norma_pesos": 0.5,
                "norma_gradiente": 0.0,
                "n_parametros": 10,
            }
        )
    d = diagnosticar(pd.DataFrame(filas), mejor_epoca=10, n_pacientes_train=20)
    assert d["capas_que_memorizan"] == ["memorizadora"]
    assert d["capas_inactivas"] == ["muerta"]
    assert d["capacidad"] == "excesiva"
    assert "memorizan" in d["mensaje"]
    d2 = diagnosticar(pd.DataFrame(filas), mejor_epoca=10, n_pacientes_train=500)
    assert d2["capacidad"] == "razonable"


def test_diagnostico_figura_y_tabla(tmp_path: Path) -> None:
    from src.modeling.diagnostico_capas import figura_pesos, historial_a_tabla

    hist = [
        {
            "epoca": e,
            "capas": {
                "lstm": {
                    "norma_pesos": 1.0 + e / 10,
                    "norma_gradiente": 0.3,
                    "n_parametros": 500,
                },
                "conv": {
                    "norma_pesos": 0.8,
                    "norma_gradiente": 0.1,
                    "n_parametros": 200,
                },
            },
        }
        for e in range(1, 11)
    ]
    tabla = historial_a_tabla(hist)
    assert set(tabla.columns) == {
        "epoca",
        "capa",
        "norma_pesos",
        "norma_gradiente",
        "n_parametros",
    }
    assert len(tabla) == 20
    ruta = figura_pesos(tabla, 6, tmp_path / "fig" / "pesos.png")
    assert ruta.exists()


def test_hibrida_registra_capas_y_usa_auc(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from src.modeling.red_hibrida import ConfigHibrida, entrenar_con_curvas

    pacientes = {f"SUBJ-{i:05d}": ("train", 150.0 + 14.0 * i) for i in range(16)}
    splits = _splits_sinteticos(tmp_path, pacientes)
    out_sec = tmp_path / "secuencias"
    construir_dataset(splits, out_sec)
    cfg = ConfigHibrida(
        epocas=40, paciencia=12, lote=32, semilla=1, criterio_paciencia="auc"
    )
    resumen = entrenar_con_curvas(out_sec, tmp_path / "out", tmp_path / "fig", cfg)
    assert resumen["criterio_paciencia"] == "auc"
    assert resumen["n_parametros"] < 28_000
    diag = resumen["diagnostico_capas"]
    assert diag["n_parametros"] > 0
    assert diag["parametros_por_paciente"] > 0
    assert {c["capa"] for c in diag["capas"]}
    assert (tmp_path / "out" / "pesos_por_capa.csv").exists()
    assert (tmp_path / "fig" / "pesos_por_capa_hibrida.png").exists()
    hist = pd.read_csv(tmp_path / "out" / "historial_hibrida.csv")
    assert "auc_val" in hist.columns
