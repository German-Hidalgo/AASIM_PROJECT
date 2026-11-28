from __future__ import annotations

import argparse
import io
import json
import math
import re
import threading
import traceback
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DIR_STATIC = Path(__file__).resolve().parent / "static"
DECLARACION = "Prueba de concepto académica. No apto para diagnóstico clínico."
AVISO_SIN_CALIBRAR = "AUC ~0,65: orientativo, no fiable para decidir"
PUERTO = 8050
HOST = "127.0.0.1"
FS = 125.0
K_CALIBRACION = 3
UMBRAL_ELEVADA = 130.0
UMBRAL_HTA = 140.0
NIVEL_INTERVALO = 0.90
MAX_BYTES = 20 * 1024 * 1024
MAX_VENTANAS_SENAL = 60
TOP_K = 6
MSG_R4 = "Paciente del test congelado: no se evalúa (R4)"
MSG_REQUIERE_PAS = "requiere PAS de calibración"

FIGURAS: dict[str, Path] = {
    "calibrado_test": RAIZ / "results" / "modeling" / "fase3" / "calibrado" / "figuras_test",
    "fase4": RAIZ / "results" / "evaluation" / "fase4" / "figuras",
    "fase5": RAIZ / "results" / "evaluation" / "fase5" / "figuras",
}
METRICAS_TEST_CALIBRADO = (
    RAIZ / "results" / "modeling" / "fase3" / "calibrado" / "metricas_hta_calibrado_test.json"
)


class PacienteTestError(Exception):
    pass


_NOMBRES: dict[str, str] = {
    "feat_pat_pie_media_ms": "PAT R→pie media (ms)",
    "feat_pat_pie_sd_ms": "Variabilidad de la PAT (ms)",
    "feat_pat_valida": "PAT válida",
    "feat_pat_n_latidos": "Latidos con PAT",
    "feat_hrv_mean_nn_ms": "Intervalo RR medio (ms)",
    "feat_hrv_sdnn_ms": "SDNN (ms)",
    "feat_hrv_rmssd_ms": "RMSSD (ms)",
    "feat_hrv_pnn50_pct": "pNN50 (%)",
    "feat_hrv_lf_ms2": "Potencia LF (ms²)",
    "feat_hrv_hf_ms2": "Potencia HF (ms²)",
    "feat_hrv_lf_hf": "Cociente LF/HF",
    "feat_hrv_sampen": "Entropía muestral (RR)",
    "feat_hrv_apen": "Entropía aproximada (RR)",
    "feat_pr_interval_ms": "Intervalo PR (ms)",
    "feat_qrs_duration_ms": "Duración del QRS (ms)",
    "feat_qt_interval_ms": "Intervalo QT (ms)",
    "feat_qtc_fridericia_ms": "QTc Fridericia (ms)",
    "feat_r_amplitude_mv": "Amplitud de la R (mV)",
    "feat_s_depth_mv": "Profundidad de la S (mV)",
    "feat_st_deviation_mv": "Desviación del ST (mV)",
    "feat_t_amplitude_mv": "Amplitud de la T (mV)",
    "feat_dvdt_max": "Pendiente máxima del QRS",
    "feat_demo_edad": "Edad (años)",
    "feat_demo_sexo_m": "Sexo (1 = M)",
}
_SENAL = {"ecg": "ECG", "ppg": "PPG"}
_ESTAD = {
    "rms": "RMS", "freq_media_hz": "frecuencia media (Hz)", "amp_picos_sd": "DE amplitud picos",
    "cruces_cero_por_s": "cruces por cero/s", "curtosis": "curtosis", "asimetria": "asimetría",
    "amp_picos_media": "amplitud media de picos", "intervalo_picos_sd_ms": "DE intervalo picos",
}


def nombre_legible(col: str) -> str:
    delta = col.startswith("delta_")
    base = col[len("delta_"):] if delta else col
    nombre = _NOMBRES.get(base)
    if nombre is None:
        m = re.match(r"feat_(ecg|ppg)_(.+)", base)
        if m and m.group(2) in _ESTAD:
            nombre = f"{_ESTAD[m.group(2)].capitalize()} del {_SENAL[m.group(1)]}"
        else:
            nombre = base.replace("feat_", "").replace("_", " ")
    return f"Δ {nombre}" if delta else nombre


@dataclass
class Modelos:
    split_por_sujeto: dict[str, str]
    pipe_cal: Any
    mod_cal: Any
    cols_cal: list[str]
    feat_cols: list[str]
    mod_pob: Any
    incertidumbre: dict[str, dict[str, float]] = field(default_factory=dict)
    fiabilidad: dict[str, dict[str, float]] = field(default_factory=dict)
    datos: dict[str, Any] = field(default_factory=dict)


def _cuantil_conformal(abs_res: np.ndarray, nivel: float = NIVEL_INTERVALO) -> float:
    n = abs_res.size
    q = min(1.0, math.ceil((n + 1) * nivel) / n)
    return float(np.quantile(abs_res, q, method="higher"))


def _incertidumbre(pred: np.ndarray, real: np.ndarray) -> dict[str, float]:
    r = np.asarray(pred, float) - np.asarray(real, float)
    return {
        "sigma": float(np.std(r, ddof=1)),
        "q90": _cuantil_conformal(np.abs(r)),
        "sesgo": float(np.mean(r)),
        "n_ventanas_val": int(r.size),
    }


def _fiabilidad(pred: np.ndarray, real: np.ndarray, umbral: float = UMBRAL_HTA) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    y = (np.asarray(real) >= umbral).astype(int)
    p = (np.asarray(pred) >= umbral).astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())

    def _div(a: int, b: int) -> float | None:
        return a / b if b else None

    return {
        "auc": float(roc_auc_score(y, pred)) if len(np.unique(y)) == 2 else None,
        "sensibilidad": _div(tp, tp + fn),
        "especificidad": _div(tn, tn + fp),
        "vpp": _div(tp, tp + fp),
        "vpn": _div(tn, tn + fn),
        "n_ventanas": int(y.size),
        "prevalencia": float(y.mean()) if y.size else None,
    }


def construir_modelos(abt: pd.DataFrame, semilla: int | None = None) -> Modelos:
    from src.modeling.config import SEMILLA_DEFAULT
    from src.modeling.escalera_modelos import ajustar_escalon, predecir_escalon
    from src.modeling.modo_calibrado import (
        ajustar_modelo_calibrado,
        columnas_delta,
        preparar_datos_calibrados,
    )
    from src.modeling.pipeline import transformar

    semilla = SEMILLA_DEFAULT if semilla is None else semilla
    abt = abt.assign(subject_id=abt["subject_id"].astype(str))
    dev = abt[abt["split"].isin(["train", "val"])]
    _, ev = preparar_datos_calibrados(dev, k_calibracion=K_CALIBRACION)
    cols_cal = columnas_delta(ev, True)
    pipe_cal, mod_cal = ajustar_modelo_calibrado(
        "lightgbm", ev[ev["split"] == "train"], cols_cal, semilla
    )
    mod_pob = ajustar_escalon(
        "4_lightgbm_regularizado",
        abt[abt["split"] == "train"].reset_index(drop=True),
        semilla=semilla,
        verbose=False,
    )

    ev_val = ev[ev["split"] == "val"]
    pred_cal = ev_val["target_base"].to_numpy(float) + mod_cal.predict(
        transformar(pipe_cal, ev_val[cols_cal]).to_numpy(float)
    )
    real_cal = ev_val["target_real"].to_numpy(float)
    val = abt[abt["split"] == "val"]
    pred_pob = predecir_escalon(mod_pob, val)
    real_pob = val["sbp_mmhg"].to_numpy(float)

    return Modelos(
        split_por_sujeto=dict(
            abt.drop_duplicates("subject_id").set_index("subject_id")["split"].astype(str)
        ),
        pipe_cal=pipe_cal,
        mod_cal=mod_cal,
        cols_cal=cols_cal,
        feat_cols=sorted(c for c in abt.columns if c.startswith("feat_")),
        mod_pob=mod_pob,
        incertidumbre={
            "calibrado": _incertidumbre(pred_cal, real_cal),
            "sin_calibrar": _incertidumbre(pred_pob, real_pob),
        },
        fiabilidad={
            "calibrado": _fiabilidad(pred_cal, real_cal),
            "sin_calibrar": _fiabilidad(pred_pob, real_pob),
        },
        datos={
            "n_pacientes": int(abt["subject_id"].nunique()),
            "n_ventanas": int(len(abt)),
            "pacientes_por_split": {
                str(k): int(v) for k, v in abt.groupby("split")["subject_id"].nunique().items()
            },
            "n_features": int(sum(c.startswith("feat_") for c in abt.columns)),
            "n_columnas_calibrado": len(cols_cal),
            "n_columnas_sin_calibrar": len(mod_pob.columnas),
        },
    )


def categoria(pas: float) -> str:
    if pas < UMBRAL_ELEVADA:
        return "Normotenso"
    if pas < UMBRAL_HTA:
        return "Elevada"
    return "Hipertensión"


def probabilidades(pred: float, sigma: float) -> dict[str, float]:
    from scipy.stats import norm

    p_norm = float(norm.cdf((UMBRAL_ELEVADA - pred) / sigma))
    p_hta = float(1.0 - norm.cdf((UMBRAL_HTA - pred) / sigma))
    p_elev = max(0.0, 1.0 - p_norm - p_hta)
    total = p_norm + p_elev + p_hta
    return {"normotenso": p_norm / total, "elevada": p_elev / total, "hipertension": p_hta / total}


def _contribuciones(modelo_lgbm: Any, X: np.ndarray, cols: list[str]) -> list[list[dict]]:
    contrib = modelo_lgbm.booster_.predict(X, pred_contrib=True)[:, :-1]
    out = []
    for fila in contrib:
        idx = np.argsort(np.abs(fila))[::-1][:TOP_K]
        out.append(
            [
                {"variable": cols[i], "nombre": nombre_legible(cols[i]),
                 "contribucion": float(fila[i])}
                for i in idx
            ]
        )
    return out


def _resultado_modo(pred: float, inc: dict[str, float], contrib: list[dict]) -> dict[str, Any]:
    return {
        "pas": float(pred),
        "intervalo_90": [float(pred - inc["q90"]), float(pred + inc["q90"])],
        "probabilidades": probabilidades(pred, inc["sigma"]),
        "probabilidades_tipo": "aproximada",
        "categoria": categoria(pred),
        "contribuciones": contrib,
    }


def metricas_fisiologicas(v: pd.Series) -> dict[str, Any]:
    def _f(c: str) -> float | None:
        x = pd.to_numeric(pd.Series([v.get(c)]), errors="coerce").iloc[0]
        return float(x) if pd.notna(x) and np.isfinite(x) else None

    nn = _f("feat_hrv_mean_nn_ms")
    return {
        "PAT R→pie (ms, incluye el retardo del monitor)": _f("feat_pat_pie_media_ms"),
        "FC (lpm)": 60000.0 / nn if nn else None,
        "PAT válida": _f("feat_pat_valida"),
        "Calidad de señal (SQI)": _f("sqi_composite"),
    }


def verificar_r4(modelos: Modelos, sujetos: Any) -> None:
    for s in pd.Series(sujetos).dropna().astype(str).unique():
        if modelos.split_por_sujeto.get(s) == "test":
            raise PacienteTestError(MSG_R4)


def _demografia(df: pd.DataFrame, edad: float | None, sexo: str | None) -> tuple[pd.DataFrame,
                                                                                 list[str]]:
    df = df.copy()
    avisos = []
    if "feat_demo_edad" not in df.columns or df["feat_demo_edad"].isna().all():
        if "age" in df.columns and pd.to_numeric(df["age"], errors="coerce").notna().any():
            df["feat_demo_edad"] = pd.to_numeric(df["age"], errors="coerce")
        elif edad is not None and np.isfinite(edad):
            df["feat_demo_edad"] = float(edad)
        else:
            df["feat_demo_edad"] = np.nan
            avisos.append("Falta la edad: el modelo sin calibrar la imputa (mediana de train).")
    if "feat_demo_sexo_m" not in df.columns or df["feat_demo_sexo_m"].isna().all():
        if "biological_sex" in df.columns and df["biological_sex"].isin(["M", "F"]).any():
            df["feat_demo_sexo_m"] = df["biological_sex"].map({"M": 1.0, "F": 0.0})
        elif sexo in ("M", "F"):
            df["feat_demo_sexo_m"] = 1.0 if sexo == "M" else 0.0
        else:
            df["feat_demo_sexo_m"] = np.nan
            avisos.append("Falta el sexo: el modelo sin calibrar lo imputa (mediana de train).")
    return df, avisos


def predecir_paciente(
    modelos: Modelos,
    ventanas: pd.DataFrame,
    pas_manguito: float | None = None,
    edad: float | None = None,
    sexo: str | None = None,
) -> dict[str, Any]:
    from src.modeling.escalera_modelos import matriz_escalon, predecir_escalon
    from src.modeling.pipeline import transformar

    df = ventanas.reset_index(drop=True)
    if "subject_id" in df.columns:
        verificar_r4(modelos, df["subject_id"])
    df, avisos = _demografia(df, edad, sexo)
    for c in modelos.feat_cols:
        if c not in df.columns:
            df[c] = np.nan
    df[modelos.feat_cols] = df[modelos.feat_cols].apply(pd.to_numeric, errors="coerce")
    n = len(df)

    inc_p = modelos.incertidumbre["sin_calibrar"]
    pred_p = predecir_escalon(modelos.mod_pob, df)
    contrib_p = _contribuciones(
        modelos.mod_pob.estimador, matriz_escalon(modelos.mod_pob, df), modelos.mod_pob.columnas
    )
    sin_cal = [_resultado_modo(pred_p[i], inc_p, contrib_p[i]) for i in range(n)]

    real = (
        pd.to_numeric(df["sbp_mmhg"], errors="coerce").to_numpy(float)
        if "sbp_mmhg" in df.columns else np.full(n, np.nan)
    )
    base_pas = None
    origen_base = None
    if n > K_CALIBRACION and np.all(np.isfinite(real[:K_CALIBRACION])):
        base_pas, origen_base = float(np.mean(real[:K_CALIBRACION])), "sbp_mmhg del archivo"
    elif pas_manguito is not None and np.isfinite(pas_manguito):
        base_pas, origen_base = float(pas_manguito), "PAS de manguito (formulario)"
    calibrado: dict[str, Any]
    if n <= K_CALIBRACION:
        calibrado = {"disponible": False,
                     "mensaje": f"requiere al menos {K_CALIBRACION + 1} ventanas"}
    elif base_pas is None:
        calibrado = {"disponible": False, "mensaje": MSG_REQUIERE_PAS}
    else:
        inc_c = modelos.incertidumbre["calibrado"]
        feats = [c[len("delta_"):] for c in modelos.cols_cal]
        base_feats = df.iloc[:K_CALIBRACION][feats].mean()
        obj = df.iloc[K_CALIBRACION:]
        delta = pd.DataFrame(
            {f"delta_{c}": obj[c].to_numpy(float) - base_feats[c] for c in feats}
        )[modelos.cols_cal]
        X = transformar(modelos.pipe_cal, delta).to_numpy(float)
        dpas = modelos.mod_cal.predict(X)
        contrib_c = _contribuciones(modelos.mod_cal, X, modelos.cols_cal)
        por_ventana: list[dict[str, Any] | None] = [None] * K_CALIBRACION
        for j in range(len(obj)):
            r = _resultado_modo(base_pas + dpas[j], inc_c, contrib_c[j])
            r["delta_vs_base"] = float(dpas[j])
            por_ventana.append(r)
        calibrado = {"disponible": True, "pas_base": base_pas, "origen_base": origen_base,
                     "por_ventana": por_ventana}

    vivo = None
    if np.isfinite(real).any():
        vivo = {}
        modos = {"sin_calibrar": [r["pas"] for r in sin_cal]}
        if calibrado.get("disponible"):
            modos["calibrado"] = [
                r["pas"] if r is not None else np.nan for r in calibrado["por_ventana"]
            ]
        for modo, preds in modos.items():
            p = np.asarray(preds, float)
            ok = np.isfinite(p) & np.isfinite(real)
            if modo == "calibrado":
                ok[:K_CALIBRACION] = False
            if not ok.any():
                continue
            q90 = modelos.incertidumbre[modo]["q90"]
            vivo[modo] = {
                "mae": float(np.mean(np.abs(p[ok] - real[ok]))),
                "pct_categoria_correcta": float(
                    np.mean([categoria(a) == categoria(b) for a, b in zip(p[ok], real[ok],
                                                                         strict=True)])
                ),
                "n_dentro_intervalo_90": int(np.sum(np.abs(p[ok] - real[ok]) <= q90)),
                "n_ventanas": int(ok.sum()),
            }
    return {
        "n_ventanas": n,
        "sin_calibrar": sin_cal,
        "calibrado": calibrado,
        "evaluacion_vivo": vivo,
        "pas_real": [None if not np.isfinite(x) else float(x) for x in real],
        "metricas_fisiologicas": [metricas_fisiologicas(df.iloc[i]) for i in range(n)],
        "avisos": avisos,
        "aviso_sin_calibrar": AVISO_SIN_CALIBRAR,
        "declaracion": DECLARACION,
    }


def analizar_senales(ecg: np.ndarray, ppg: np.ndarray | None, fs: float = FS) -> dict[str, Any]:
    from src.features.signal_features import (
        DESCARTE_INICIAL_S,
        VENTANA_PAT_S,
        detectar_picos_ppg,
        emparejar_r_pie,
        filtrar_ppg,
        pies_ppg,
    )
    from src.preprocessing.filters import FilterConfig, apply_filter_chain
    from src.sqi.quality_assessment import pan_tompkins_detector

    e = np.asarray(ecg, dtype=np.float64).ravel()
    ecg_f = apply_filter_chain(e, FilterConfig(fs)).signal
    r = np.asarray(pan_tompkins_detector(ecg_f, fs), dtype=np.int64)
    out: dict[str, Any] = {
        "ecg": ecg_f.tolist(), "ppg": None, "r": r.tolist(), "picos": [], "pies": [],
        "pares": [], "etiqueta_pat": "PAT R→pie (incluye el retardo del monitor)",
    }
    if ppg is None:
        return out
    p = np.asarray(ppg, dtype=np.float64).ravel()
    if p.size != e.size or not np.all(np.isfinite(p)) or np.ptp(p) == 0:
        return out
    ppg_f = filtrar_ppg(p, fs)
    picos = detectar_picos_ppg(ppg_f, fs)
    pies = pies_ppg(ppg_f, picos, fs)
    pares = emparejar_r_pie(r[r >= round(DESCARTE_INICIAL_S * fs)], pies, fs, VENTANA_PAT_S)
    out.update(
        {
            "ppg": ppg_f.tolist(),
            "picos": [int(x) for x in picos],
            "pies": [int(x) for x in pies],
            "pares": [
                {"r_idx": int(ri), "pie_idx": int(pi), "pat_ms": 1e3 * (pi - ri) / fs}
                for ri, pi in pares
            ],
        }
    )
    return out


def _senales_y_features(
    ecg: np.ndarray, ppg: np.ndarray | None, fs: float,
    edad: Any = None, sexo: Any = None, extras: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any] | None]]:
    from src.serving.inferencia import features_de_ventana

    ecg = np.atleast_2d(np.asarray(ecg, dtype=np.float64))
    ppg_m = None if ppg is None else np.atleast_2d(np.asarray(ppg, dtype=np.float64))
    n = ecg.shape[0]
    extras = extras or {}

    def _i(v: Any, i: int) -> Any:
        if v is None or np.ndim(v) == 0:
            return v.item() if hasattr(v, "item") else v
        return np.asarray(v).ravel()[i].item()

    filas, senales = [], []
    for i in range(n):
        p_i = None if ppg_m is None else ppg_m[i]
        sx = _i(sexo, i)
        fila = features_de_ventana(ecg[i], p_i, fs, edad=_i(edad, i),
                                   sexo=str(sx) if sx is not None else None)
        for k, arr in extras.items():
            if np.ndim(arr) >= 1 and i < len(arr):
                fila[k] = np.asarray(arr).ravel()[i].item()
        filas.append(fila)
        senales.append(analizar_senales(ecg[i], p_i, fs) if i < MAX_VENTANAS_SENAL else None)
    return pd.DataFrame(filas), senales


def _leer_archivo(
    contenido: bytes, nombre: str, edad: float | None, sexo: str | None
) -> tuple[pd.DataFrame, list[dict[str, Any] | None], str]:
    ext = Path(nombre).suffix.lower()
    if ext == ".csv":
        return pd.read_csv(io.BytesIO(contenido)), [], "tabular"
    if ext == ".json":
        datos = json.loads(contenido.decode("utf-8"))
        if isinstance(datos, dict) and isinstance(datos.get("ecg"), list):
            ecg = np.asarray(datos["ecg"], float)
            ppg = np.asarray(datos["ppg"], float) if "ppg" in datos else None
            extras = {k: np.atleast_1d(np.asarray(datos[k]))
                      for k in ("subject_id", "win_index", "sbp_mmhg") if k in datos}
            df, sen = _senales_y_features(ecg, ppg, float(datos.get("fs", FS)),
                                          datos.get("edad", edad), datos.get("sexo", sexo), extras)
            return df, sen, "senales"
        if isinstance(datos, dict):
            datos = datos.get("ventanas", [datos])
        return pd.DataFrame(datos), [], "tabular"
    if ext == ".npz":
        with np.load(io.BytesIO(contenido), allow_pickle=False) as z:
            if "ecg" not in z.files:
                raise ValueError("El archivo .npz debe contener un arreglo 'ecg'.")
            fs = float(z["fs"].flat[0]) if "fs" in z.files and z["fs"].size else FS
            extras = {k: z[k] for k in ("subject_id", "win_index", "sbp_mmhg") if k in z.files}
            df, sen = _senales_y_features(
                z["ecg"], z["ppg"] if "ppg" in z.files else None, fs,
                z["edad"] if "edad" in z.files else edad,
                z["sexo"].astype(str) if "sexo" in z.files else sexo, extras,
            )
            return df, sen, "senales"
    if ext == ".mat":
        from scipy.io import loadmat

        mat = loadmat(io.BytesIO(contenido))
        claves = {k.lower(): k for k in mat if not k.startswith("__")}
        if "ecg" not in claves:
            raise ValueError("El archivo .mat debe contener la variable 'ecg' (y opcional 'ppg').")
        ppg = np.asarray(mat[claves["ppg"]], float) if "ppg" in claves else None
        df, sen = _senales_y_features(np.asarray(mat[claves["ecg"]], float), ppg, FS, edad, sexo)
        return df, sen, "senales"
    raise ValueError(f"Formato no soportado: {ext}. Use .csv, .json, .npz o .mat.")


def procesar_archivo(
    contenido: bytes,
    nombre: str,
    modelos: Modelos,
    edad: float | None = None,
    sexo: str | None = None,
    pas_manguito: float | None = None,
) -> dict[str, Any]:
    df, senales, tipo = _leer_archivo(contenido, nombre, edad, sexo)
    if df.empty:
        raise ValueError("El archivo no tiene ventanas.")
    avisos = []
    if "subject_id" in df.columns:
        verificar_r4(modelos, df["subject_id"])
        sujetos = df["subject_id"].astype(str).unique()
        if len(sujetos) > 1:
            avisos.append(f"El archivo trae {len(sujetos)} pacientes: se evalúa solo {sujetos[0]}.")
            keep = (df["subject_id"].astype(str) == sujetos[0]).to_numpy()
            df = df[keep]
            senales = [s for s, k in zip(senales, keep, strict=False) if k] if senales else []
    orden = np.argsort(df["win_index"].to_numpy(), kind="stable") if "win_index" in df.columns \
        else np.arange(len(df))
    df = df.iloc[orden].reset_index(drop=True)
    senales = [senales[i] for i in orden] if senales else []
    if "quality_flag" in df.columns:
        q = pd.to_numeric(df["quality_flag"], errors="coerce")
        ok = (q == 0).to_numpy()
        if ok.any() and not ok.all():
            avisos.append(f"Se descartaron {int((~ok).sum())} ventana(s) rechazadas por calidad.")
            df = df[ok].reset_index(drop=True)
            senales = [s for s, k in zip(senales, ok, strict=False) if k] if senales else []
    res = predecir_paciente(modelos, df, pas_manguito, edad, sexo)
    res["avisos"] = avisos + res["avisos"]
    res.update({"tipo": tipo, "archivo": nombre, "senales": senales or None,
                "paciente_id": str(df["subject_id"].iloc[0]) if "subject_id" in df.columns
                else None})
    return res


def generar_ejemplo(modelos: Modelos, abt: pd.DataFrame) -> dict[str, Any]:
    val = abt[abt["split"] == "val"].assign(subject_id=lambda d: d["subject_id"].astype(str))
    conteos = val.groupby("subject_id").size()
    candidatos = sorted(conteos[conteos >= K_CALIBRACION + 2].index)
    sid = np.random.RandomState(42).choice(candidatos) if candidatos else val["subject_id"].iloc[0]
    pac = val[val["subject_id"] == sid].sort_values("win_index").reset_index(drop=True)
    res = predecir_paciente(modelos, pac)
    senales: list[dict[str, Any] | None] = []
    ruta = RAIZ / "data" / "splits" / "val" / str(sid) / "senales.npz"
    if ruta.exists():
        with np.load(ruta, allow_pickle=False) as z:
            win = z["win_index"]
            for w in pac["win_index"].to_numpy()[:MAX_VENTANAS_SENAL]:
                j = np.flatnonzero(win == int(w))
                senales.append(
                    analizar_senales(z["ecg"][j[0]], z["ppg"][j[0]] if "ppg" in z.files else None)
                    if j.size else None
                )
    res.update({"tipo": "ejemplo", "paciente_id": str(sid), "senales": senales or None,
                "nota": f"Paciente de validación con {len(pac)} ventanas; las primeras "
                        f"{K_CALIBRACION} sirven de calibración."})
    return res


_ESTADO: dict[str, Any] = {"estado": "cargando", "modelos": None, "abt": None, "error": None}


def _metricas_test_calibrado() -> dict[str, Any] | None:
    if not METRICAS_TEST_CALIBRADO.exists():
        return None
    d = json.loads(METRICAS_TEST_CALIBRADO.read_text(encoding="utf-8"))
    out = {"n_pacientes": d.get("n_pacientes"), "n_ventanas": d.get("n_ventanas"),
           "mae": d.get("regresion", {}).get("mae_modelo")}
    for nivel in ("ventana", "paciente"):
        m = d.get("modelo", {}).get(nivel, {})
        rec, bal = m.get("rec"), m.get("bal_acc")
        out[nivel] = {
            "auc": m.get("auc"), "sensibilidad": rec, "vpp": m.get("prec"),
            "especificidad": (2 * bal - rec) if rec is not None and bal is not None else None,
            "vpn": None,
        }
    return out


def estado_publico() -> dict[str, Any]:
    if _ESTADO["estado"] != "operativo":
        return {"estado": _ESTADO["estado"], "error": _ESTADO["error"], "declaracion": DECLARACION}
    m: Modelos = _ESTADO["modelos"]
    return {
        "estado": "operativo",
        "declaracion": DECLARACION,
        "aviso_sin_calibrar": AVISO_SIN_CALIBRAR,
        "modelos": {
            "calibrado": {"tipo": "LightGBM ΔPAS", "k_calibracion": K_CALIBRACION,
                          "n_columnas": len(m.cols_cal)},
            "sin_calibrar": {"tipo": "LightGBM regularizado (escalón 4)",
                             "n_columnas": len(m.mod_pob.columnas)},
        },
        "datos": m.datos,
        "incertidumbre_val": m.incertidumbre,
        "fiabilidad_val": m.fiabilidad,
        "test_calibrado": _metricas_test_calibrado(),
    }


def _precargar() -> None:
    try:
        from src.modeling.abt import cargar_abt
        from src.modeling.config import ConfigFase3

        abt = cargar_abt(ConfigFase3().abt_dir)
        _ESTADO["abt"] = abt
        _ESTADO["modelos"] = construir_modelos(abt)
        _ESTADO["estado"] = "operativo"
        print("[interfaz] modelos listos", flush=True)
    except Exception as exc:  # noqa: BLE001
        _ESTADO["estado"], _ESTADO["error"] = "error", f"{type(exc).__name__}: {exc}"
        traceback.print_exc()


def _limpiar(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _limpiar(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_limpiar(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _limpiar(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    return obj


def _partes_multipart(body: bytes, content_type: str) -> tuple[dict[str, str], tuple | None]:
    m = re.search(r"boundary=([^;\s]+)", content_type)
    if not m:
        raise ValueError("Boundary multipart inválido.")
    campos: dict[str, str] = {}
    archivo = None
    for parte in body.split(b"--" + m.group(1).strip("\"'").encode()):
        fin = parte.find(b"\r\n\r\n")
        if fin < 0:
            continue
        cab = parte[:fin].decode("utf-8", errors="replace")
        dato = parte[fin + 4:]
        if dato.endswith(b"\r\n"):
            dato = dato[:-2]
        nom = re.search(r'name="([^"]+)"', cab)
        fn = re.search(r'filename="([^"]*)"', cab)
        if fn:
            archivo = (Path(fn.group(1)).name or "archivo", dato)
        elif nom:
            campos[nom.group(1)] = dato.decode("utf-8", errors="replace").strip()
    return campos, archivo


def _num(v: str | None) -> float | None:
    try:
        x = float(str(v).replace(",", "."))
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


class Handler(BaseHTTPRequestHandler):
    def _json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(_limpiar(data), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, data: bytes, tipo: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path == "/":
            self._bytes((DIR_STATIC / "interfaz.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/estado":
            self._json(estado_publico())
        elif path == "/api/ejemplo":
            if _ESTADO["estado"] != "operativo":
                self._json({"error": "Los modelos aún se están cargando."}, 503)
                return
            try:
                self._json(generar_ejemplo(_ESTADO["modelos"], _ESTADO["abt"]))
            except Exception as exc:  # noqa: BLE001
                self._json({"error": str(exc), "traza": traceback.format_exc()}, 500)
        elif path == "/api/figuras":
            self._json({g: sorted(p.name for p in d.glob("*.png")) if d.is_dir() else []
                        for g, d in FIGURAS.items()})
        elif path.startswith("/api/figuras/"):
            partes = unquote(path[len("/api/figuras/"):]).split("/")
            if len(partes) != 2 or partes[0] not in FIGURAS:
                self._json({"error": "Figura no encontrada"}, 404)
                return
            ruta = FIGURAS[partes[0]] / Path(partes[1]).name
            if ruta.suffix == ".png" and ruta.is_file():
                self._bytes(ruta.read_bytes(), "image/png")
            else:
                self._json({"error": "Figura no encontrada"}, 404)
        else:
            self._json({"error": "Ruta no encontrada"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        largo = int(self.headers.get("Content-Length", 0) or 0)
        if largo > MAX_BYTES:
            self._json({"error": "Archivo demasiado grande (máximo 20 MB)."}, 413)
            return
        if path != "/api/cargar-archivo":
            self._json({"error": "Ruta no encontrada"}, 404)
            return
        if _ESTADO["estado"] != "operativo":
            self._json({"error": "Los modelos aún se están cargando."}, 503)
            return
        try:
            body = self.rfile.read(largo) if largo else b""
            campos, archivo = _partes_multipart(body, self.headers.get("Content-Type", ""))
            if archivo is None:
                self._json({"error": "No se encontró archivo en la petición."}, 400)
                return
            sexo = campos.get("sexo") if campos.get("sexo") in ("M", "F") else None
            res = procesar_archivo(
                archivo[1], archivo[0], _ESTADO["modelos"],
                edad=_num(campos.get("edad")), sexo=sexo,
                pas_manguito=_num(campos.get("pas_manguito")),
            )
            self._json(res)
        except PacienteTestError as exc:
            self._json({"error": str(exc)}, 403)
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": str(exc), "traza": traceback.format_exc()}, 500)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Interfaz web local de AASIM (dos modelos).")
    p.add_argument("--puerto", type=int, default=PUERTO)
    p.add_argument("--no-navegador", action="store_true")
    args = p.parse_args(argv)
    print(f"[interfaz] {DECLARACION}")
    print(f"[interfaz] http://{HOST}:{args.puerto} (precargando modelos...)", flush=True)
    threading.Thread(target=_precargar, daemon=True).start()
    servidor = ThreadingHTTPServer((HOST, args.puerto), Handler)
    if not args.no_navegador:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{HOST}:{args.puerto}")).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        servidor.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
