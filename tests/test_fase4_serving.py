from __future__ import annotations

import csv

import numpy as np
import pandas as pd
import pytest
from synthetic_fase4 import abt_sintetica

from src.modeling.escalera_modelos import ajustar_escalon, predecir_escalon
from src.serving.empaquetar import empaquetar, siguiente_version
from src.serving.inferencia import IntegridadError, ModeloAASIM

PARAMETROS = {
    "sigma_residuos": 9.0,
    "q_90": 14.0,
    "umbrales_hta": [140.0, 130.0],
    "bordes_categoria": [120.0, 140.0],
    "cortes_decision": {"140": {"youden": 138.0, "sens_090": 132.0, "costo_min": 130.0}},
}


@pytest.fixture()
def artefacto(tmp_path):
    abt = abt_sintetica()
    train = abt[abt["split"] == "train"].reset_index(drop=True)
    m = ajustar_escalon("3_ridge_nucleo", train, semilla=1)
    art = {"pipeline": m.pipeline, "estimador": m.estimador, "columnas": m.columnas,
           "escalon": m.id_escalon, "semilla": 1, "target": "sbp_mmhg"}
    destino = empaquetar(tmp_path / "modelos", art, train, PARAMETROS, version="1.0.0",
                         hash_datos="h", origen_modelo="prueba")
    val = abt[abt["split"] == "val"].reset_index(drop=True)
    return destino, m, val


def test_ida_y_vuelta_predice_igual(artefacto) -> None:
    destino, m, val = artefacto
    modelo = ModeloAASIM.cargar(destino)
    out = modelo.predecir(val)
    assert (out["estado"] == "ok").all()
    assert np.allclose(out["sbp_pred_mmhg"], predecir_escalon(m, val))
    assert np.allclose(out["intervalo_90_ls"] - out["intervalo_90_li"], 2 * PARAMETROS["q_90"])
    for nombre in ("modelo.joblib", "esquema_entrada.json", "esquema_salida.json",
                   "parametros_inferencia.json", "model_card.md", "manifiesto.json"):
        assert (destino / nombre).is_file()


def test_byte_modificado_lanza_integridad(artefacto) -> None:
    destino, _, _ = artefacto
    ruta = destino / "modelo.joblib"
    datos = bytearray(ruta.read_bytes())
    datos[len(datos) // 2] ^= 0xFF
    ruta.write_bytes(bytes(datos))
    with pytest.raises(IntegridadError):
        ModeloAASIM.cargar(destino)


def test_fila_sin_feature_rechazada_y_las_demas_ok(artefacto) -> None:
    destino, _, val = artefacto
    modelo = ModeloAASIM.cargar(destino)
    v = val.head(5).copy()
    v.loc[v.index[2], "feat_pat_pico_media_ms"] = np.nan
    out = modelo.predecir(v)
    assert out.loc[v.index[2], "estado"] == "rechazada"
    assert str(out.loc[v.index[2], "motivo_rechazo"]).startswith(("valor_no_finito", "falta_feature"))
    assert (out.drop(index=v.index[2])["estado"] == "ok").all()
    out2 = modelo.predecir(val.head(3).drop(columns=["feat_pat_pico_media_ms"]))
    assert (out2["estado"] == "rechazada").all()
    assert out2["motivo_rechazo"].str.startswith("falta_feature").all()


def test_quality_flag_1_rechazada_por_calidad(artefacto) -> None:
    destino, _, val = artefacto
    modelo = ModeloAASIM.cargar(destino)
    v = val.head(3).copy()
    v.loc[v.index[0], "quality_flag"] = 1
    out = modelo.predecir(v)
    assert out.loc[v.index[0], "estado"] == "rechazada"
    assert out.loc[v.index[0], "motivo_rechazo"] == "calidad_senal"
    assert np.isnan(out.loc[v.index[0], "sbp_pred_mmhg"])


def test_salida_valida_contra_esquema_y_es_determinista(artefacto) -> None:
    destino, _, val = artefacto
    modelo = ModeloAASIM.cargar(destino)
    v = val.head(6).copy()
    v.loc[v.index[1], "quality_flag"] = 1
    a = modelo.predecir(v)
    b = modelo.predecir(v)
    assert modelo.validar_salida(a) == []
    pd.testing.assert_frame_equal(a, b)


def test_advertencia_fuera_de_rango_no_rechaza(artefacto) -> None:
    destino, _, val = artefacto
    modelo = ModeloAASIM.cargar(destino)
    v = val.head(2).copy()
    v.loc[v.index[0], "feat_pat_pico_media_ms"] = 10_000.0
    out = modelo.predecir(v)
    assert out.loc[v.index[0], "estado"] == "ok"
    assert out.loc[v.index[0], "advertencia"] == "fuera_de_rango_entrenamiento"


def test_version_semantica(artefacto, tmp_path) -> None:
    destino, m, _ = artefacto
    dir_modelos = destino.parent
    assert siguiente_version(dir_modelos, m.columnas, "h", PARAMETROS) == "1.0.0"
    assert siguiente_version(dir_modelos, m.columnas, "h", {**PARAMETROS, "q_90": 15.0}) == "1.0.1"
    assert siguiente_version(dir_modelos, m.columnas, "otro", PARAMETROS) == "1.1.0"
    assert siguiente_version(dir_modelos, m.columnas[:1], "h", PARAMETROS) == "2.0.0"


def test_extremo_a_extremo_igual_que_por_features(artefacto, tmp_path) -> None:
    pytest.importorskip("h5py")
    import h5py
    import synthetic_pulsedb as sp

    from src.ingestion import pulsedb_sample as ps
    from src.serving.inferencia import features_de_ventana

    sp.escribir_sujeto(tmp_path / "p1.mat", 6, seed=3)
    fila = pd.Series({"subject_id": "SUBJ-00001", "source": "MIMIC", "biological_sex": "M", "Subj_Age": 50.0})
    encabezado = ps.columnas_salida()
    with open(tmp_path / "v.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(encabezado)
        ps.procesar_sujeto(tmp_path / "p1.mat", fila, 6, np.random.default_rng(0), w,
                           encabezado[len(ps.COLUMNAS_BASE):], tmp_path / "npy", None, factor_intentos=1)
    entrenamiento = pd.read_csv(tmp_path / "v.csv")
    cols = ["feat_pat_pie_media_ms", "feat_pat_pie_sd_ms", "feat_ecg_picos_lpm",
            "feat_ppg_curtosis", "feat_ecg_rms"]
    ecgs, ppgs = [], []
    with h5py.File(tmp_path / "p1.mat", "r") as h:
        g = h["Subj_Wins"]
        for _, r in entrenamiento.iterrows():
            j = int(r["win_index"])
            ecg = ps._leer(h, g, "ECG_Raw", j).ravel().astype(np.float64)
            ppg = ps._leer(h, g, "PPG_Raw", j).ravel().astype(np.float64)
            ecgs.append(ecg)
            ppgs.append(ppg)
            inf = features_de_ventana(ecg, ppg, 125.0)
            assert int(inf["quality_flag"]) == int(r["quality_flag"])
            esperado = r[cols].to_numpy(dtype=float)
            obtenido = np.array([inf[c] for c in cols], dtype=float)
            assert np.allclose(esperado, obtenido, rtol=1e-6, atol=1e-6, equal_nan=True)

    destino, _, _ = artefacto
    modelo = ModeloAASIM.cargar(destino)
    por_features = modelo.predecir(entrenamiento)
    extremo = modelo.predecir_senales(np.vstack(ecgs), np.vstack(ppgs), 125.0)
    assert list(por_features["estado"]) == list(extremo["estado"])
    assert np.allclose(
        por_features["sbp_pred_mmhg"].to_numpy(float),
        extremo["sbp_pred_mmhg"].to_numpy(float),
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )
