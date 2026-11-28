#!/usr/bin/env python3

from __future__ import annotations

import io
import json
import os
import sys
import threading
import traceback
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent / "AASIM_PROYECTO"
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

DECLARACION = "Prueba de concepto académica. No apto para diagnóstico clínico."
PUERTO = 8000
FS = 125.0
MUESTRAS_VENTANA = 1250
K_CALIBRACION = 3
UMBRAL_HTA = 140.0
UMBRAL_ELEVADA = 130.0
ALPHA_RIDGE = 100.0

_cache: dict[str, Any] = {}


def _cargar_abt() -> pd.DataFrame:
    if "abt" not in _cache:
        from src.modeling.abt import cargar_abt
        _cache["abt"] = cargar_abt(RAIZ / "data" / "processed" / "pulsedb_abt")
    return _cache["abt"]


def _cargar_modelo_calibrado():
    if "ridge" not in _cache:
        from sklearn.linear_model import Ridge
        from src.modeling.modo_calibrado import preparar_datos_calibrados
        from src.modeling.pipeline import ajustar, construir_pipeline, transformar

        abt = _cargar_abt()
        _, ev = preparar_datos_calibrados(abt, k_calibracion=K_CALIBRACION)
        tr = ev[ev["split"] == "train"].copy()

        delta_cols = sorted(c for c in ev.columns if c.startswith("delta_feat_"))
        pipe = ajustar(construir_pipeline(tuple(delta_cols)), tr[delta_cols])

        from src.modeling.pipeline import transformar as _transformar
        Xtr = _transformar(pipe, tr[delta_cols]).to_numpy(dtype=float)
        ytr = tr["delta_target"].to_numpy(dtype=float)

        ridge = Ridge(alpha=ALPHA_RIDGE, random_state=20260920)
        ridge.fit(Xtr, ytr)

        _cache["ridge"] = ridge
        _cache["pipe_delta"] = pipe
        _cache["delta_cols"] = delta_cols
        _cache["ev_full"] = ev
    return _cache["ridge"], _cache["pipe_delta"], _cache["delta_cols"]


def _cargar_modelo_poblacional():
    if "modelo_poblacional" not in _cache:
        from sklearn.linear_model import Ridge
        from src.modeling.pipeline import ajustar, construir_pipeline, transformar

        abt = _cargar_abt()
        feat_cols = sorted(c for c in abt.columns if c.startswith("feat_"))
        train = abt[abt["split"] == "train"]

        pipe = ajustar(construir_pipeline(tuple(feat_cols)), train[feat_cols])
        X = transformar(pipe, train[feat_cols]).to_numpy(dtype=float)
        y = train["sbp_mmhg"].to_numpy(dtype=float)

        try:
            import lightgbm as lgb
            modelo = lgb.LGBMRegressor(
                n_estimators=1000, learning_rate=0.03, num_leaves=7,
                max_depth=3, min_child_samples=50, subsample=0.7,
                colsample_bytree=0.7, reg_lambda=2.0, verbose=-1,
                random_state=20260920
            )
            modelo.fit(X, y)
            _cache["tipo_poblacional"] = "LightGBM Regularizado"
        except Exception:
            modelo = Ridge(alpha=10.0, random_state=20260920)
            modelo.fit(X, y)
            _cache["tipo_poblacional"] = "Ridge"

        _cache["modelo_poblacional"] = modelo
        _cache["pipe_poblacional"] = pipe
        _cache["feat_cols"] = feat_cols
    return (_cache["modelo_poblacional"], _cache["pipe_poblacional"],
            _cache["feat_cols"], _cache["tipo_poblacional"])


def _extraer_features_ventana(ecg: np.ndarray, ppg: np.ndarray | None) -> dict[str, Any]:
    from src.serving.inferencia import features_de_ventana
    return features_de_ventana(ecg, ppg, FS)


def _clasificar_pas(pas: float) -> dict[str, Any]:
    if pas < UMBRAL_ELEVADA:
        return {"categoria": "Normotenso", "color": "#38a169", "emoji": "🟢"}
    elif pas < UMBRAL_HTA:
        return {"categoria": "Elevada", "color": "#dd6b20", "emoji": "🟡"}
    else:
        return {"categoria": "Hipertensión", "color": "#e53e3e", "emoji": "🔴"}


def _probabilidades_clasificacion(pas: float, sigma: float = 19.1) -> dict[str, float]:
    from scipy.stats import norm
    p_norm = float(norm.cdf((UMBRAL_ELEVADA - pas) / sigma))
    p_hta = float(1.0 - norm.cdf((UMBRAL_HTA - pas) / sigma))
    p_elev = max(0.0, 1.0 - p_norm - p_hta)
    return {
        "normotenso": round(p_norm, 4),
        "elevada": round(p_elev, 4),
        "hipertension": round(p_hta, 4),
    }


def _explicabilidad_modelo(modelo, X_fila, feat_names, top_k=6) -> list[dict]:
    contrib = None
    if hasattr(modelo, "coef_"):
        coefs = np.ravel(modelo.coef_)
        contrib = X_fila.ravel() * coefs
    elif hasattr(modelo, "booster_"):
        try:
            shap_vals = modelo.booster_.predict(X_fila, pred_contrib=True)
            contrib = np.ravel(shap_vals[0, :-1])
        except Exception:
            contrib = None
    if contrib is None:
        return []
    indices = np.argsort(np.abs(contrib))[::-1][:top_k]
    return [
        {
            "variable": feat_names[i] if i < len(feat_names) else f"feat_{i}",
            "contribucion": float(contrib[i]),
            "direccion": "↑" if contrib[i] > 0 else "↓"
        }
        for i in indices
    ]


def _analizar_senales_visual(ecg: np.ndarray, ppg: np.ndarray | None, fs: float = FS) -> dict[str, Any]:
    from src.features.signal_features import (
        DESCARTE_INICIAL_S,
        VENTANA_PAT_S,
        detectar_picos_ppg,
        filtrar_ppg,
    )
    from src.preprocessing.filters import FilterConfig, apply_filter_chain
    from src.sqi.quality_assessment import pan_tompkins_detector

    ecg_arr = np.asarray(ecg, dtype=np.float64).ravel()
    ecg_f = apply_filter_chain(ecg_arr, FilterConfig(fs)).signal
    r_picos = pan_tompkins_detector(ecg_f, fs)

    ppg_f_list = None
    ppg_picos = np.empty(0, dtype=np.int64)
    pat_pares: list[dict[str, Any]] = []

    if ppg is not None:
        ppg_arr = np.asarray(ppg, dtype=np.float64).ravel()
        if ppg_arr.size == ecg_arr.size and np.all(np.isfinite(ppg_arr)) and np.ptp(ppg_arr) > 0:
            ppg_f = filtrar_ppg(ppg_arr, fs)
            ppg_picos = detectar_picos_ppg(ppg_f, fs)
            ppg_f_list = ppg_f.tolist()

            lo, hi = int(VENTANA_PAT_S[0] * fs), int(VENTANA_PAT_S[1] * fs)
            r_valid = r_picos[r_picos >= round(DESCARTE_INICIAL_S * fs)]
            q = np.sort(ppg_picos)
            for ri in r_valid:
                k = int(np.searchsorted(q, ri + lo))
                if k < q.size and q[k] <= ri + hi:
                    pat_ms = 1e3 * (int(q[k]) - int(ri)) / fs
                    if pat_ms > 0:
                        pat_pares.append({
                            "r_idx": int(ri),
                            "ppg_idx": int(q[k]),
                            "pat_ms": round(pat_ms, 1),
                        })

    return {
        "ecg": ecg_f.tolist(),
        "ppg": ppg_f_list,
        "r_picos": [int(x) for x in r_picos],
        "ppg_picos": [int(x) for x in ppg_picos],
        "pat_pares": pat_pares,
    }


def _cargar_metricas_referencia() -> dict[str, Any]:
    ruta = RAIZ / "results" / "modeling" / "fase3" / "calibrado" / "metricas_hta_calibrado_val.json"
    if ruta.exists():
        return json.loads(ruta.read_text(encoding="utf-8"))
    ruta2 = RAIZ / "results" / "modeling" / "fase3" / "calibrado" / "resumen_calibrado.json"
    if ruta2.exists():
        return json.loads(ruta2.read_text(encoding="utf-8"))
    return {}


def _cargar_escalera() -> dict[str, Any]:
    ruta = RAIZ / "results" / "modeling" / "fase3" / "escalera_modelos.json"
    if ruta.exists():
        return json.loads(ruta.read_text(encoding="utf-8"))
    return {}


def predecir_calibrado(
    ventanas_calib: list[dict], ventana_objetivo: dict
) -> dict[str, Any]:
    from src.modeling.pipeline import transformar

    ridge, pipe, delta_cols = _cargar_modelo_calibrado()

    feat_cols_base = [c.replace("delta_", "", 1) for c in delta_cols]
    base_feats = {}
    base_target_vals = []
    for vc in ventanas_calib:
        for c in feat_cols_base:
            val = vc.get(c)
            if val is not None and np.isfinite(float(val)):
                base_feats.setdefault(c, []).append(float(val))
        if "sbp_mmhg" in vc and vc["sbp_mmhg"] is not None:
            base_target_vals.append(float(vc["sbp_mmhg"]))

    base_means = {c: float(np.mean(vals)) for c, vals in base_feats.items() if vals}
    base_target = float(np.mean(base_target_vals)) if base_target_vals else 120.0

    delta_dict = {}
    for c in feat_cols_base:
        dc = f"delta_{c}"
        val_obj = ventana_objetivo.get(c)
        if val_obj is not None and np.isfinite(float(val_obj)) and c in base_means:
            delta_dict[dc] = float(val_obj) - base_means[c]
        else:
            delta_dict[dc] = np.nan

    df_delta = pd.DataFrame([{c: delta_dict.get(c, np.nan) for c in delta_cols}])
    X = transformar(pipe, df_delta).to_numpy(dtype=float)

    delta_pred = float(ridge.predict(X)[0])
    pas_estimada = base_target + delta_pred

    clas = _clasificar_pas(pas_estimada)
    probs = _probabilidades_clasificacion(pas_estimada, sigma=19.1)
    explicacion = _explicabilidad_modelo(ridge, X, delta_cols)

    metricas_fisio = {}
    for key, label in [
        ("feat_pat_pico_media_ms", "PAT medio (ms)"),
        ("feat_ecg_picos_lpm", "FC ECG (lpm)"),
        ("feat_ppg_picos_lpm", "FC PPG (lpm)"),
        ("sqi_composite", "Calidad de señal (SQI)"),
    ]:
        v = ventana_objetivo.get(key)
        if v is not None and np.isfinite(float(v)):
            metricas_fisio[label] = round(float(v), 2)

    return {
        "modo": "calibrado",
        "pas_estimada_mmhg": round(pas_estimada, 2),
        "delta_pas_mmhg": round(delta_pred, 2),
        "pas_base_calibracion_mmhg": round(base_target, 2),
        "categoria_riesgo": clas["categoria"],
        "color_semaforo": clas["color"],
        "emoji": clas["emoji"],
        "probabilidades_clasificacion": probs,
        "explicabilidad": explicacion,
        "metricas_fisiologicas": metricas_fisio,
        "k_calibracion": len(ventanas_calib),
        "declaracion": DECLARACION,
    }


def predecir_poblacional(ventanas: list[dict]) -> list[dict[str, Any]]:
    from src.modeling.pipeline import transformar

    modelo, pipe, feat_cols, tipo = _cargar_modelo_poblacional()
    resultados = []

    for v in ventanas:
        row = {}
        for c in feat_cols:
            val = v.get(c)
            row[c] = float(val) if val is not None and np.isfinite(float(val)) else np.nan
        df = pd.DataFrame([row])
        X = transformar(pipe, df).to_numpy(dtype=float)
        pas = float(modelo.predict(X)[0])
        clas = _clasificar_pas(pas)
        probs = _probabilidades_clasificacion(pas, sigma=21.5)
        explicacion = _explicabilidad_modelo(modelo, X, feat_cols)

        metricas_fisio = {}
        for key, label in [
            ("feat_pat_pico_media_ms", "PAT medio (ms)"),
            ("feat_ecg_picos_lpm", "FC ECG (lpm)"),
            ("feat_ppg_picos_lpm", "FC PPG (lpm)"),
            ("sqi_composite", "Calidad de señal (SQI)"),
        ]:
            val = v.get(key)
            if val is not None and np.isfinite(float(val)):
                metricas_fisio[label] = round(float(val), 2)

        resultados.append({
            "modo": "poblacional",
            "tipo_modelo": tipo,
            "pas_estimada_mmhg": round(pas, 2),
            "categoria_riesgo": clas["categoria"],
            "color_semaforo": clas["color"],
            "emoji": clas["emoji"],
            "probabilidades_clasificacion": probs,
            "explicabilidad": explicacion,
            "metricas_fisiologicas": metricas_fisio,
            "declaracion": DECLARACION,
        })

    return resultados


def generar_ejemplo() -> dict[str, Any]:
    abt = _cargar_abt()
    val = abt[abt["split"] == "val"]

    conteos = val.groupby("subject_id").size()
    candidatos = conteos[conteos >= K_CALIBRACION + 2].index.tolist()
    if not candidatos:
        candidatos = conteos[conteos >= K_CALIBRACION + 1].index.tolist()

    rng = np.random.RandomState(42)
    sid = rng.choice(candidatos) if candidatos else val["subject_id"].iloc[0]
    paciente = val[val["subject_id"] == sid].sort_values("win_index")

    feat_cols = sorted(c for c in abt.columns if c.startswith("feat_"))
    contexto_cols = ["subject_id", "win_index", "sbp_mmhg", "dbp_mmhg",
                     "quality_flag", "source", "biological_sex", "age"]
    cols_usar = [c for c in contexto_cols if c in paciente.columns] + feat_cols

    ventanas_dict = []
    for _, fila in paciente.iterrows():
        d = {}
        for c in cols_usar:
            v = fila[c]
            if isinstance(v, (np.integer, np.floating)):
                v = float(v) if isinstance(v, np.floating) else int(v)
            if isinstance(v, float) and not np.isfinite(v):
                v = None
            d[c] = v
        ventanas_dict.append(d)

    senales_ecg = []
    senales_ppg = []
    splits_dir = RAIZ / "data" / "splits"
    npz_path = splits_dir / "val" / str(sid) / "senales.npz"
    if npz_path.exists():
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                win_indices = z["win_index"]
                for _, fila in paciente.iterrows():
                    idx = np.flatnonzero(win_indices == int(fila["win_index"]))
                    if idx.size > 0:
                        senales_ecg.append(z["ecg"][idx[0]].astype(float).tolist())
                        if "ppg" in z.files:
                            senales_ppg.append(z["ppg"][idx[0]].astype(float).tolist())
                        else:
                            senales_ppg.append(None)
                    else:
                        senales_ecg.append(None)
                        senales_ppg.append(None)
        except Exception:
            pass

    analisis_visual = None
    idx_vis = 3 if len(senales_ecg) > 3 else (len(senales_ecg) - 1)
    if idx_vis >= 0 and senales_ecg[idx_vis] is not None:
        try:
            ppg_v = senales_ppg[idx_vis] if idx_vis < len(senales_ppg) else None
            analisis_visual = _analizar_senales_visual(
                np.asarray(senales_ecg[idx_vis]),
                np.asarray(ppg_v) if ppg_v is not None else None,
                FS,
            )
        except Exception:
            analisis_visual = None

    return {
        "paciente_id": str(sid),
        "n_ventanas": len(ventanas_dict),
        "ventanas": ventanas_dict,
        "senales_ecg": senales_ecg if senales_ecg else None,
        "senales_ppg": senales_ppg if senales_ppg else None,
        "analisis_visual": analisis_visual,
        "fs_hz": FS,
        "ventana_duracion_s": 10.0,
        "nota": f"Paciente de validación con {len(ventanas_dict)} ventanas. "
                f"Las primeras {K_CALIBRACION} sirven como calibración.",
    }


def _sanitizar_json(obj: Any) -> Any:
    import math
    if isinstance(obj, dict):
        return {str(k): _sanitizar_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitizar_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_sanitizar_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if obj is None or isinstance(obj, (str, int)):
        return obj
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return str(obj)


def _procesar_arreglos_senales(
    ecg: np.ndarray,
    ppg: np.ndarray | None,
    extras: dict[str, np.ndarray] | None = None,
    fs: float = FS,
) -> dict[str, Any]:
    ecg = np.atleast_2d(np.asarray(ecg, dtype=np.float64))
    ppg_m = np.atleast_2d(np.asarray(ppg, dtype=np.float64)) if ppg is not None else None
    extras = extras or {}
    ventanas = []
    senales_ecg = []
    senales_ppg = []
    for i in range(ecg.shape[0]):
        ppg_i = ppg_m[i] if ppg_m is not None and i < ppg_m.shape[0] else None
        feats = _extraer_features_ventana(ecg[i], ppg_i)
        for col_extra, arr in extras.items():
            if i < len(arr) and col_extra not in ("ecg", "ppg"):
                val = arr[i]
                feats[col_extra] = val
        ventanas.append(feats)
        senales_ecg.append(ecg[i].tolist())
        if ppg_i is not None:
            senales_ppg.append(ppg_i.tolist())

    indices_validos = [i for i, v in enumerate(ventanas) if v.get("quality_flag", 0) == 0]
    if indices_validos and len(indices_validos) < len(ventanas):
        ventanas = [ventanas[i] for i in indices_validos]
        senales_ecg = [senales_ecg[i] for i in indices_validos]
        if senales_ppg:
            senales_ppg = [senales_ppg[i] for i in indices_validos]

    analisis_visual = None
    idx_vis = 3 if len(senales_ecg) > 3 else 0
    if senales_ecg:
        try:
            ppg_v = senales_ppg[idx_vis] if idx_vis < len(senales_ppg) else None
            analisis_visual = _analizar_senales_visual(
                np.asarray(senales_ecg[idx_vis]),
                np.asarray(ppg_v) if ppg_v is not None else None,
                fs,
            )
        except Exception:
            analisis_visual = None

    return _sanitizar_json({
        "tipo": "senales",
        "ventanas": ventanas,
        "n_ventanas": len(ventanas),
        "senales_ecg": senales_ecg,
        "senales_ppg": senales_ppg if senales_ppg else None,
        "analisis_visual": analisis_visual,
        "fs_hz": fs,
    })


def procesar_archivo(contenido: bytes, nombre: str) -> dict[str, Any]:
    ext = Path(nombre).suffix.lower()

    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(contenido))
        if "win_index" in df.columns:
            df = df.sort_values("win_index", kind="stable")
        if "quality_flag" in df.columns:
            df_ok = df[pd.to_numeric(df["quality_flag"], errors="coerce") == 0]
            if not df_ok.empty:
                df = df_ok
        ventanas = df.to_dict(orient="records")
        return _sanitizar_json({"tipo": "tabular", "ventanas": ventanas, "n_ventanas": len(ventanas)})

    elif ext == ".json":
        datos = json.loads(contenido.decode("utf-8"))
        if isinstance(datos, list):
            return _sanitizar_json({"tipo": "tabular", "ventanas": datos, "n_ventanas": len(datos)})
        elif isinstance(datos, dict):
            if "ecg" in datos and isinstance(datos["ecg"], list):
                return _procesar_arreglos_senales(
                    np.asarray(datos["ecg"]),
                    np.asarray(datos["ppg"]) if "ppg" in datos else None,
                )
            if "ventanas" in datos:
                return _sanitizar_json({"tipo": "tabular", "ventanas": datos["ventanas"],
                        "n_ventanas": len(datos["ventanas"])})
            return _sanitizar_json({"tipo": "tabular", "ventanas": [datos], "n_ventanas": 1})

    elif ext == ".npz":
        with np.load(io.BytesIO(contenido), allow_pickle=False) as z:
            ecg = z["ecg"] if "ecg" in z.files else None
            ppg = z["ppg"] if "ppg" in z.files else None
            if ecg is None:
                return {"error": "El archivo .npz debe contener un arreglo 'ecg'."}
            fs = float(z["fs"].flat[0]) if "fs" in z.files and z["fs"].size > 0 else FS
            extras = {}
            for k in ("win_index", "sbp_mmhg", "dbp_mmhg", "quality_flag"):
                if k in z.files and z[k].ndim >= 1:
                    extras[k] = z[k]
            return _procesar_arreglos_senales(ecg, ppg, extras=extras, fs=fs)

    elif ext == ".mat":
        from scipy.io import loadmat
        mat = loadmat(io.BytesIO(contenido))
        claves = {k.lower(): k for k in mat.keys() if not k.startswith("__")}
        ecg_key = claves.get("ecg")
        ppg_key = claves.get("ppg")
        if ecg_key is None:
            return {"error": "El archivo .mat debe contener la variable 'ecg' (opcionalmente 'ppg')."}
        ecg = np.asarray(mat[ecg_key], dtype=float)
        ppg = np.asarray(mat[ppg_key], dtype=float) if ppg_key is not None else None
        return _procesar_arreglos_senales(ecg, ppg)

    return {"error": f"Formato no soportado: {ext}. Use .csv, .json, .npz o .mat."}


def generar_html() -> str:
    return _HTML_COMPLETO


class AASIMHandler(BaseHTTPRequestHandler):
    def _responder_json(self, data: Any, status: int = 200):
        limpio = _sanitizar_json(data)
        body = json.dumps(limpio, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _responder_html(self, html: str):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _leer_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length > 0 else b""

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/":
            self._responder_html(generar_html())

        elif path == "/api/estado":
            try:
                metricas = _cargar_metricas_referencia()
                escalera = _cargar_escalera()
                abt = _cargar_abt()
                feat_cols = sorted(c for c in abt.columns if c.startswith("feat_"))
                self._responder_json({
                    "estado": "operativo",
                    "proyecto": "AASIM — Sistema de Estimación Continua de PAS",
                    "version": "1.0.0",
                    "declaracion": DECLARACION,
                    "modelos_disponibles": {
                        "calibrado": {
                            "tipo": "Ridge Delta-PAS",
                            "k_calibracion": K_CALIBRACION,
                            "alpha": ALPHA_RIDGE,
                        },
                        "poblacional": {
                            "tipo": "LightGBM Regularizado / Ridge",
                            "n_features": len(feat_cols),
                        },
                    },
                    "datos": {
                        "n_pacientes": int(abt["subject_id"].nunique()),
                        "n_ventanas": len(abt),
                        "splits": abt["split"].value_counts().to_dict(),
                        "sbp_rango": [float(abt["sbp_mmhg"].min()),
                                      float(abt["sbp_mmhg"].max())],
                    },
                    "metricas_referencia": {
                        k: v for k, v in metricas.items()
                        if not k.startswith("_")
                    } if metricas else "No disponibles",
                    "esquema_variables": {
                        "features": feat_cols[:20],
                        "total_features": len(feat_cols),
                        "target": "sbp_mmhg",
                        "fs_hz": FS,
                        "ventana_s": 10.0,
                    },
                })
            except Exception as e:
                self._responder_json({"error": str(e)}, 500)

        elif path == "/api/ejemplo":
            try:
                ejemplo = generar_ejemplo()
                self._responder_json(ejemplo)
            except Exception as e:
                self._responder_json({"error": str(e), "traza": traceback.format_exc()}, 500)

        elif path.startswith("/api/figuras/"):
            nombre = path.split("/api/figuras/", 1)[1]
            ruta = RAIZ / "results" / "modeling" / "fase3" / "calibrado" / "figuras" / nombre
            if not ruta.exists():
                ruta = RAIZ / "results" / "evaluation" / "fase4" / "figuras" / nombre
            if not ruta.exists():
                ruta = RAIZ / "results" / "evaluation" / "fase5" / "figuras" / nombre
            if ruta.exists() and ruta.suffix == ".png":
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                data = ruta.read_bytes()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self._responder_json({"error": f"Figura no encontrada: {nombre}"}, 404)

        else:
            self._responder_json({"error": "Ruta no encontrada"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")

        if path == "/api/predecir":
            try:
                body = json.loads(self._leer_body().decode("utf-8"))
                modo = body.get("modo", "calibrado")

                if modo == "calibrado":
                    ventanas_calib = body.get("ventanas_calibracion", [])
                    ventana_obj = body.get("ventana_objetivo", {})

                    if "ecg" in ventana_obj and isinstance(ventana_obj["ecg"], list):
                        ecg = np.array(ventana_obj["ecg"], dtype=float)
                        ppg = np.array(ventana_obj["ppg"], dtype=float) if "ppg" in ventana_obj else None
                        ventana_obj = _extraer_features_ventana(ecg, ppg)

                    for i, vc in enumerate(ventanas_calib):
                        if "ecg" in vc and isinstance(vc["ecg"], list):
                            ecg = np.array(vc["ecg"], dtype=float)
                            ppg = np.array(vc["ppg"], dtype=float) if "ppg" in vc else None
                            ventanas_calib[i] = _extraer_features_ventana(ecg, ppg)

                    if len(ventanas_calib) < K_CALIBRACION:
                        self._responder_json({
                            "error": f"Se necesitan al menos {K_CALIBRACION} ventanas de calibración."
                        }, 400)
                        return

                    resultado = predecir_calibrado(ventanas_calib, ventana_obj)
                    self._responder_json(resultado)

                elif modo == "poblacional":
                    ventanas = body.get("ventanas", [body] if "ventana_objetivo" not in body else [])

                    for i, v in enumerate(ventanas):
                        if "ecg" in v and isinstance(v["ecg"], list):
                            ecg = np.array(v["ecg"], dtype=float)
                            ppg = np.array(v["ppg"], dtype=float) if "ppg" in v else None
                            ventanas[i] = _extraer_features_ventana(ecg, ppg)

                    resultados = predecir_poblacional(ventanas)
                    self._responder_json(resultados if len(resultados) > 1 else resultados[0])

                else:
                    self._responder_json({"error": f"Modo no válido: {modo}"}, 400)

            except Exception as e:
                self._responder_json({"error": str(e), "traza": traceback.format_exc()}, 500)

        elif path == "/api/cargar-archivo":
            try:
                content_type = self.headers.get("Content-Type", "")
                body = self._leer_body()

                if "multipart/form-data" in content_type:
                    import re
                    m_b = re.search(r'boundary=([^;\s]+)', content_type)
                    if not m_b:
                        self._responder_json({"error": "Boundary multipart inválido."}, 400)
                        return
                    boundary = m_b.group(1).strip('"\'')
                    parts = body.split(f"--{boundary}".encode())
                    for part in parts:
                        if b"filename=" in part:
                            header_end = part.find(b"\r\n\r\n")
                            if header_end < 0:
                                continue
                            headers_raw = part[:header_end].decode("utf-8", errors="replace")
                            contenido = part[header_end + 4:]
                            if contenido.endswith(b"\r\n"):
                                contenido = contenido[:-2]

                            m_fn = re.search(r'filename="([^"]+)"', headers_raw)
                            if not m_fn:
                                m_fn = re.search(r'filename=([^\r\n;]+)', headers_raw)
                            nombre = m_fn.group(1).strip('"\' ') if m_fn else "archivo"
                            nombre = Path(nombre).name

                            resultado = procesar_archivo(contenido, nombre)

                            if "ventanas" in resultado and "error" not in resultado:
                                preds = predecir_poblacional(resultado["ventanas"])
                                resultado["predicciones"] = preds

                            self._responder_json(resultado)
                            return
                    self._responder_json({"error": "No se encontró archivo en la petición."}, 400)
                else:
                    datos = json.loads(body.decode("utf-8"))
                    import base64
                    nombre = datos.get("nombre", "datos.json")
                    contenido = base64.b64decode(datos["contenido"])
                    resultado = procesar_archivo(contenido, nombre)
                    if "ventanas" in resultado and "error" not in resultado:
                        preds = predecir_poblacional(resultado["ventanas"])
                        resultado["predicciones"] = preds
                    self._responder_json(resultado)

            except Exception as e:
                self._responder_json({"error": str(e), "traza": traceback.format_exc()}, 500)

        else:
            self._responder_json({"error": "Ruta no encontrada"}, 404)

    def log_message(self, format, *args):
        pass


_HTML_COMPLETO = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AASIM — Sistema de Estimación de Presión Arterial</title>
<style>
:root {
  --primary: #2b6cb0;
  --primary-dark: #1a365d;
  --success: #38a169;
  --warning: #dd6b20;
  --danger: #e53e3e;
  --bg: #f7fafc;
  --card-bg: #ffffff;
  --text: #1a202c;
  --text-muted: #718096;
  --border: #e2e8f0;
  --shadow: 0 4px 6px -1px rgba(0,0,0,.1), 0 2px 4px -1px rgba(0,0,0,.06);
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, sans-serif;
  background: var(--bg); color: var(--text); line-height: 1.6;
}
.header {
  background: linear-gradient(135deg, var(--primary-dark) 0%, var(--primary) 100%);
  color: white; padding: 1.5rem 2rem; text-align: center;
  box-shadow: 0 2px 10px rgba(0,0,0,.2);
}
.header h1 { font-size: 1.8rem; margin-bottom: .3rem; letter-spacing: .5px; }
.header p { font-size: .85rem; opacity: .85; }
.disclaimer {
  background: #fff3cd; border-left: 4px solid #ffc107; padding: .6rem 1rem;
  font-size: .78rem; color: #856404; text-align: center;
}
.container { max-width: 1400px; margin: 0 auto; padding: 1.5rem; }
.grid-2 { display: grid; grid-template-columns: 380px 1fr; gap: 1.5rem; }
@media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
.card {
  background: var(--card-bg); border-radius: 12px; padding: 1.5rem;
  box-shadow: var(--shadow); border: 1px solid var(--border);
}
.card-title {
  font-size: 1.05rem; font-weight: 700; color: var(--primary-dark);
  margin-bottom: 1rem; padding-bottom: .5rem; border-bottom: 2px solid var(--border);
}
.mode-toggle {
  display: flex; border-radius: 8px; overflow: hidden;
  border: 2px solid var(--primary); margin-bottom: 1rem;
}
.mode-btn {
  flex: 1; padding: .7rem; text-align: center; cursor: pointer;
  font-weight: 600; font-size: .85rem; transition: all .2s;
  background: white; color: var(--primary); border: none;
}
.mode-btn.active { background: var(--primary); color: white; }
.mode-btn:hover:not(.active) { background: #ebf4ff; }
.btn {
  display: inline-block; padding: .65rem 1.2rem; border: none; border-radius: 8px;
  font-size: .85rem; font-weight: 600; cursor: pointer; transition: all .2s;
  text-align: center;
}
.btn-primary { background: var(--primary); color: white; }
.btn-primary:hover { background: var(--primary-dark); }
.btn-success { background: var(--success); color: white; }
.btn-success:hover { background: #2f855a; }
.btn-warning { background: var(--warning); color: white; }
.btn-sm { padding: .45rem .8rem; font-size: .78rem; }
.btn-block { display: block; width: 100%; }
.drop-zone {
  border: 2px dashed var(--border); border-radius: 10px; padding: 2rem 1rem;
  text-align: center; cursor: pointer; transition: all .3s;
  background: #f9fafb; margin-bottom: 1rem;
}
.drop-zone:hover, .drop-zone.dragover {
  border-color: var(--primary); background: #ebf4ff;
}
.drop-zone p { font-size: .85rem; color: var(--text-muted); }
.drop-zone .icon { font-size: 2.5rem; margin-bottom: .5rem; }
input[type="file"] { display: none; }
.result-big {
  text-align: center; padding: 1.5rem; border-radius: 12px; margin-bottom: 1rem;
}
.result-big .value { font-size: 3.5rem; font-weight: 800; line-height: 1.1; }
.result-big .unit { font-size: 1rem; color: var(--text-muted); }
.result-big .label { font-size: .85rem; margin-top: .3rem; font-weight: 600; }
.metric-grid { display: grid; grid-template-columns: 1fr 1fr; gap: .6rem; margin: .8rem 0; }
.metric-item {
  background: #f7fafc; padding: .6rem; border-radius: 8px;
  border: 1px solid var(--border); text-align: center;
}
.metric-item .val { font-size: 1.1rem; font-weight: 700; color: var(--primary-dark); }
.metric-item .lbl { font-size: .7rem; color: var(--text-muted); }
table { width: 100%; border-collapse: collapse; font-size: .82rem; }
th { background: var(--primary); color: white; padding: .55rem .5rem; text-align: center; }
td { padding: .5rem; border-bottom: 1px solid var(--border); text-align: center; }
tr:nth-child(even) { background: #f7fafc; }
.bar-chart { margin: .8rem 0; }
.bar-row { display: flex; align-items: center; margin-bottom: .4rem; }
.bar-label { width: 160px; font-size: .72rem; color: var(--text-muted); text-align: right; padding-right: .5rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar-track { flex: 1; height: 22px; background: #edf2f7; border-radius: 4px; overflow: hidden; position: relative; }
.bar-fill { height: 100%; border-radius: 4px; transition: width .5s ease; display: flex; align-items: center; padding-left: .4rem; font-size: .7rem; color: white; font-weight: 600; }
.bar-fill.pos { background: linear-gradient(90deg, #4299e1, #2b6cb0); }
.bar-fill.neg { background: linear-gradient(90deg, #fc8181, #e53e3e); }
.signal-canvas { width: 100%; height: 150px; border: 1px solid var(--border); border-radius: 8px; background: #1a202c; margin-bottom: .5rem; }
.tab-bar { display: flex; border-bottom: 2px solid var(--border); margin-bottom: 1rem; }
.tab-btn {
  padding: .5rem 1rem; cursor: pointer; font-size: .82rem; font-weight: 600;
  border: none; background: none; color: var(--text-muted); border-bottom: 3px solid transparent;
  transition: all .2s;
}
.tab-btn.active { color: var(--primary); border-bottom-color: var(--primary); }
.tab-content { display: none; }
.tab-content.active { display: block; }
.loading {
  display: none; text-align: center; padding: 2rem;
}
.loading.show { display: block; }
.spinner {
  width: 40px; height: 40px; border: 4px solid var(--border);
  border-top-color: var(--primary); border-radius: 50%;
  animation: spin .8s linear infinite; margin: 0 auto .8rem;
}
@keyframes spin { to { transform: rotate(360deg); } }
.calib-table { margin: .8rem 0; }
.status-badge {
  display: inline-block; padding: .15rem .5rem; border-radius: 12px;
  font-size: .72rem; font-weight: 600;
}
.badge-green { background: #c6f6d5; color: #22543d; }
.badge-yellow { background: #fefcbf; color: #744210; }
.badge-red { background: #fed7d7; color: #742a2a; }
.info-row { display: flex; justify-content: space-between; padding: .3rem 0; font-size: .82rem; border-bottom: 1px solid #f0f0f0; }
.info-row .k { color: var(--text-muted); }
.info-row .v { font-weight: 600; }
.section-title { font-size: .9rem; font-weight: 700; color: var(--primary-dark); margin: 1rem 0 .5rem; }
</style>
</head>
<body>
<div class="header">
  <h1>🫀 AASIM — Estimación Continua de Presión Arterial</h1>
  <p>Software como Dispositivo Médico (SaMD) · ECG + PPG → PAS (mmHg) · PulseDB v2.0</p>
</div>
<div class="disclaimer">
  ⚠️ Prueba de concepto académica. <strong>No apto para diagnóstico clínico.</strong>
  Resultados orientativos dentro de un entorno controlado de investigación.
</div>
<div class="container">
<div class="grid-2">

<!-- ======= PANEL IZQUIERDO ======= -->
<div>
  <div class="card" style="margin-bottom:1rem;">
    <div class="card-title">⚙️ Configuración</div>

    <div class="mode-toggle">
      <button class="mode-btn active" onclick="setMode('calibrado')" id="btn-calib">
        🎯 Modo Calibrado
      </button>
      <button class="mode-btn" onclick="setMode('poblacional')" id="btn-pobl">
        📊 Modo Poblacional
      </button>
    </div>

    <div id="info-calibrado" style="font-size:.78rem; color:var(--text-muted); margin-bottom:.8rem;">
      Usa 3 ventanas de calibración base + 1 ventana objetivo. Calcula la variación
      ΔP<sub>AS</sub> respecto a la toma inicial (AUC por paciente = 0.886).
    </div>
    <div id="info-poblacional" style="display:none; font-size:.78rem; color:var(--text-muted); margin-bottom:.8rem;">
      Predicción directa sin calibración previa. Menor precisión pero no requiere
      toma inicial con manguito.
    </div>
  </div>

  <div class="card" style="margin-bottom:1rem;">
    <div class="card-title">📂 Carga de Datos</div>

    <div class="drop-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
      <div class="icon">📁</div>
      <p><strong>Arrastre archivos aquí</strong><br>o haga clic para seleccionar</p>
      <p style="font-size:.72rem; margin-top:.3rem;">.csv · .json · .npz · .mat</p>
    </div>
    <input type="file" id="fileInput" accept=".csv,.json,.npz,.mat" onchange="handleFile(this)">
    <div id="file-info" style="display:none; font-size:.78rem; margin-bottom:.8rem; padding:.5rem; background:#f7fafc; border-radius:6px;"></div>

    <button class="btn btn-success btn-block" onclick="cargarEjemplo()" id="btn-ejemplo" style="margin-bottom:.8rem;">
      🧪 Cargar Paciente de Ejemplo
    </button>

    <details style="border-top:1px solid var(--border); padding-top:.6rem;">
      <summary style="cursor:pointer; font-size:.82rem; font-weight:600; color:var(--primary-dark);">
        ⌨️ Entrada Manual Rápida
      </summary>
      <div style="margin-top:.6rem; display:grid; grid-template-columns:1fr 1fr; gap:.5rem; font-size:.78rem;">
        <div>
          <label style="color:var(--text-muted);">PAT medio (ms)</label>
          <input id="man-pat" type="number" step="1" value="230" style="width:100%; padding:.35rem; border:1px solid var(--border); border-radius:6px;">
        </div>
        <div>
          <label style="color:var(--text-muted);">FC ECG (lpm)</label>
          <input id="man-fc" type="number" step="1" value="75" style="width:100%; padding:.35rem; border:1px solid var(--border); border-radius:6px;">
        </div>
        <div>
          <label style="color:var(--text-muted);">RMSSD HRV (ms)</label>
          <input id="man-rmssd" type="number" step="0.5" value="28" style="width:100%; padding:.35rem; border:1px solid var(--border); border-radius:6px;">
        </div>
        <div>
          <label style="color:var(--text-muted);">PAS Base (mmHg)</label>
          <input id="man-base" type="number" step="1" value="122" style="width:100%; padding:.35rem; border:1px solid var(--border); border-radius:6px;">
        </div>
      </div>
      <button class="btn btn-primary btn-sm btn-block" onclick="predecirManual()" style="margin-top:.6rem;">
        Calcular con Parámetros Manuales
      </button>
    </details>
  </div>

  <div class="card" id="card-estado" style="margin-bottom:1rem;">
    <div class="card-title">📡 Estado del Sistema</div>
    <div id="estado-info"><em>Conectando...</em></div>
  </div>

  <div class="card" id="card-calib-table" style="display:none;">
    <div class="card-title">📋 Ventanas de Calibración</div>
    <div id="calib-table-content"></div>
  </div>
</div>

<!-- ======= PANEL DERECHO ======= -->
<div>
  <div class="loading" id="loading">
    <div class="spinner"></div>
    <p>Procesando señales y calculando predicción...</p>
  </div>

  <!-- Resultado principal -->
  <div class="card" id="resultado-card" style="display:none; margin-bottom:1rem;">
    <div class="card-title">🩺 Resultado de la Predicción</div>

    <div class="result-big" id="result-display" style="background:#f0fff4;">
      <div class="value" id="pas-value">---</div>
      <div class="unit">mmHg</div>
      <div class="label" id="pas-label">PAS Estimada</div>
    </div>

    <div style="text-align:center; margin-bottom:1rem;">
      <span class="status-badge" id="categoria-badge">—</span>
      <span id="delta-info" style="display:none; font-size:.82rem; margin-left:.5rem;"></span>
    </div>

    <div id="prob-clasificacion" style="display:none; margin-bottom:1rem; font-size:.78rem;"></div>

    <div class="metric-grid" id="metricas-fisio"></div>
  </div>

  <!-- Tabs de detalle -->
  <div class="card" id="detalle-card" style="display:none;">
    <div class="tab-bar">
      <button class="tab-btn active" onclick="showTab('tab-explicabilidad')">📊 Explicabilidad</button>
      <button class="tab-btn" onclick="showTab('tab-senales')">📈 Señales ECG/PPG</button>
      <button class="tab-btn" onclick="showTab('tab-comparativa')">📋 Tabla Comparativa</button>
      <button class="tab-btn" onclick="showTab('tab-metricas-ref')">🏆 Métricas del Proyecto</button>
    </div>

    <!-- Explicabilidad -->
    <div class="tab-content active" id="tab-explicabilidad">
      <div class="section-title">Variables que más influyeron en la predicción</div>
      <div class="bar-chart" id="explicabilidad-chart"></div>
      <p style="font-size:.72rem; color:var(--text-muted); margin-top:.5rem;">
        Las barras muestran la contribución de cada variable fisiológica.
        Azul (↑) empuja la PAS hacia arriba; Rojo (↓) hacia abajo.
      </p>
    </div>

    <!-- Señales -->
    <div class="tab-content" id="tab-senales">
      <div class="section-title">ECG (10 s, 125 Hz)</div>
      <canvas class="signal-canvas" id="canvas-ecg"></canvas>
      <div class="section-title">PPG (10 s, 125 Hz)</div>
      <canvas class="signal-canvas" id="canvas-ppg"></canvas>
      <p style="font-size:.72rem; color:var(--text-muted); margin-top:.5rem;">
        🔴 Picos R del ECG · 🟢 Picos sistólicos del PPG · Intervalo PAT marcado.
      </p>
    </div>

    <!-- Comparativa -->
    <div class="tab-content" id="tab-comparativa">
      <div class="section-title">Ventanas de Calibración vs. Ventana Evaluada</div>
      <div id="tabla-comparativa"></div>
    </div>

    <!-- Métricas de referencia -->
    <div class="tab-content" id="tab-metricas-ref">
      <div class="section-title">Métricas Definitivas del Proyecto AASIM</div>
      <table id="tabla-metricas-ref">
        <tr><th>Métrica</th><th>Por Ventana</th><th>Por Paciente</th></tr>
      </table>
      <div style="margin-top:1rem;">
        <div class="section-title">Figuras del Proyecto</div>
        <div style="display:grid; grid-template-columns: 1fr 1fr; gap:.5rem;" id="figuras-grid"></div>
      </div>
    </div>
  </div>
</div>

</div>
</div>

<script>
// =========================================================================
// Estado global
// =========================================================================
let currentMode = 'calibrado';
let currentData = null;

// =========================================================================
// Modo
// =========================================================================
function setMode(mode) {
  currentMode = mode;
  document.getElementById('btn-calib').classList.toggle('active', mode === 'calibrado');
  document.getElementById('btn-pobl').classList.toggle('active', mode === 'poblacional');
  document.getElementById('info-calibrado').style.display = mode === 'calibrado' ? 'block' : 'none';
  document.getElementById('info-poblacional').style.display = mode === 'poblacional' ? 'block' : 'none';
  document.getElementById('card-calib-table').style.display = 'none';
  if (currentData) runPrediction();
}

// =========================================================================
// Tabs
// =========================================================================
function showTab(id) {
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  event.target.classList.add('active');
}

// =========================================================================
// Drag & Drop
// =========================================================================
const dropZone = document.getElementById('dropZone');
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('dragover');
  if (e.dataTransfer.files.length) handleFileObj(e.dataTransfer.files[0]);
});

function handleFile(input) { if (input.files.length) handleFileObj(input.files[0]); }

async function handleFileObj(file) {
  const info = document.getElementById('file-info');
  info.style.display = 'block';
  info.innerHTML = `📄 <strong>${file.name}</strong> (${(file.size/1024).toFixed(1)} KB) — procesando...`;

  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch('/api/cargar-archivo', { method: 'POST', body: formData });
    const data = await res.json();
    if (data.error) { info.innerHTML = `❌ Error: ${data.error}`; return; }
    info.innerHTML = `✅ <strong>${file.name}</strong> — ${data.n_ventanas} ventana(s) detectada(s)`;
    currentData = data;
    if (data.ventanas && data.ventanas.length > 0) {
      await runPrediction();
    } else if (data.predicciones) {
      showResults(data.predicciones[0] || data.predicciones);
    }
  } catch (e) { info.innerHTML = `❌ Error: ${e.message}`; }
}

// =========================================================================
// Cargar ejemplo
// =========================================================================
async function cargarEjemplo() {
  const btn = document.getElementById('btn-ejemplo');
  btn.disabled = true; btn.textContent = '⏳ Cargando...';
  document.getElementById('loading').classList.add('show');

  try {
    const res = await fetch('/api/ejemplo');
    const data = await res.json();
    if (data.error) { alert('Error: ' + data.error); return; }
    currentData = data;
    document.getElementById('file-info').style.display = 'block';
    document.getElementById('file-info').innerHTML =
      `🧪 Paciente <strong>${data.paciente_id}</strong> — ${data.n_ventanas} ventanas (validación)`;
    await runPrediction();
  } catch (e) { alert('Error: ' + e.message); }
  finally { btn.disabled = false; btn.textContent = '🧪 Cargar Paciente de Ejemplo'; }
}

// =========================================================================
// Entrada Manual Rápida
// =========================================================================
async function predecirManual() {
  const pat = parseFloat(document.getElementById('man-pat').value) || 230;
  const fc = parseFloat(document.getElementById('man-fc').value) || 75;
  const rmssd = parseFloat(document.getElementById('man-rmssd').value) || 28;
  const basePas = parseFloat(document.getElementById('man-base').value) || 122;

  const winObj = {
    feat_pat_pico_media_ms: pat,
    feat_ecg_picos_lpm: fc,
    feat_ppg_picos_lpm: fc,
    feat_hrv_rmssd_ms: rmssd,
    sqi_composite: 0.92,
  };
  const winCalib = [
    { sbp_mmhg: basePas, feat_pat_pico_media_ms: 245, feat_ecg_picos_lpm: 72, feat_hrv_rmssd_ms: 30 },
    { sbp_mmhg: basePas, feat_pat_pico_media_ms: 243, feat_ecg_picos_lpm: 73, feat_hrv_rmssd_ms: 29 },
    { sbp_mmhg: basePas, feat_pat_pico_media_ms: 244, feat_ecg_picos_lpm: 72, feat_hrv_rmssd_ms: 30 },
  ];

  currentData = { ventanas: [...winCalib, winObj] };
  document.getElementById('file-info').style.display = 'block';
  document.getElementById('file-info').innerHTML =
    `⌨️ Entrada manual — PAT=${pat} ms · FC=${fc} lpm · PAS base=${basePas} mmHg`;
  await runPrediction();
}

// =========================================================================
// Predicción
// =========================================================================
async function runPrediction() {
  if (!currentData || !currentData.ventanas || !currentData.ventanas.length) return;
  document.getElementById('loading').classList.add('show');

  try {
    let body;
    const ventanas = currentData.ventanas;

    if (currentMode === 'calibrado' && ventanas.length >= 4) {
      body = {
        modo: 'calibrado',
        ventanas_calibracion: ventanas.slice(0, 3),
        ventana_objetivo: ventanas[3]
      };
      showCalibTable(ventanas);
    } else {
      body = {
        modo: 'poblacional',
        ventanas: [ventanas[ventanas.length > 3 ? 3 : ventanas.length - 1]]
      };
    }

    const res = await fetch('/api/predecir', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    const data = await res.json();
    if (data.error) { alert('Error: ' + data.error); return; }
    showResults(data);

    // Señales (usar análisis visual con picos R, picos PPG y PAT si existe)
    const vis = currentData.analisis_visual;
    if (vis && vis.ecg) {
      drawSignal('canvas-ecg', vis.ecg, '#4299e1', vis.r_picos, '#e53e3e', 'R', vis.pat_pares);
      if (vis.ppg) {
        drawSignal('canvas-ppg', vis.ppg, '#48bb78', vis.ppg_picos, '#38a169', 'PPG', vis.pat_pares);
      }
    } else {
      const idx = currentData.senales_ecg && currentData.senales_ecg.length > 3 ? 3 : 0;
      if (currentData.senales_ecg && currentData.senales_ecg[idx]) {
        drawSignal('canvas-ecg', currentData.senales_ecg[idx], '#4299e1');
      }
      if (currentData.senales_ppg && currentData.senales_ppg[idx]) {
        drawSignal('canvas-ppg', currentData.senales_ppg[idx], '#48bb78');
      }
    }
  } catch (e) { alert('Error: ' + e.message); }
  finally { document.getElementById('loading').classList.remove('show'); }
}

// =========================================================================
// Mostrar resultados
// =========================================================================
function showResults(data) {
  document.getElementById('loading').classList.remove('show');
  document.getElementById('resultado-card').style.display = 'block';
  document.getElementById('detalle-card').style.display = 'block';

  const pas = data.pas_estimada_mmhg;
  document.getElementById('pas-value').textContent = pas.toFixed(1);
  document.getElementById('pas-value').style.color = data.color_semaforo;

  const bg = pas < 130 ? '#f0fff4' : pas < 140 ? '#fffff0' : '#fff5f5';
  document.getElementById('result-display').style.background = bg;

  const badge = document.getElementById('categoria-badge');
  badge.textContent = `${data.emoji || ''} ${data.categoria_riesgo}`;
  badge.className = 'status-badge ' +
    (pas < 130 ? 'badge-green' : pas < 140 ? 'badge-yellow' : 'badge-red');

  const deltaInfo = document.getElementById('delta-info');
  if (data.delta_pas_mmhg !== undefined) {
    deltaInfo.style.display = 'inline';
    const sign = data.delta_pas_mmhg >= 0 ? '+' : '';
    deltaInfo.innerHTML = `ΔPAS: <strong>${sign}${data.delta_pas_mmhg.toFixed(1)}</strong> mmHg · Base: ${data.pas_base_calibracion_mmhg?.toFixed(1) || '—'} mmHg`;
  } else { deltaInfo.style.display = 'none'; }

  // Probabilidades de clasificación
  const probEl = document.getElementById('prob-clasificacion');
  if (data.probabilidades_clasificacion) {
    const p = data.probabilidades_clasificacion;
    probEl.style.display = 'block';
    probEl.innerHTML = `
      <div style="display:flex; gap:.4rem; justify-content:center; flex-wrap:wrap;">
        <span class="status-badge badge-green">Normotenso: ${(p.normotenso*100).toFixed(1)}%</span>
        <span class="status-badge badge-yellow">Elevada: ${(p.elevada*100).toFixed(1)}%</span>
        <span class="status-badge badge-red">Hipertensión: ${(p.hipertension*100).toFixed(1)}%</span>
      </div>`;
  } else { probEl.style.display = 'none'; }

  // Métricas fisiológicas
  const mGrid = document.getElementById('metricas-fisio');
  mGrid.innerHTML = '';
  if (data.metricas_fisiologicas) {
    for (const [lbl, val] of Object.entries(data.metricas_fisiologicas)) {
      mGrid.innerHTML += `<div class="metric-item"><div class="val">${val}</div><div class="lbl">${lbl}</div></div>`;
    }
  }

  // Explicabilidad
  const chart = document.getElementById('explicabilidad-chart');
  chart.innerHTML = '';
  if (data.explicabilidad && data.explicabilidad.length) {
    const maxAbs = Math.max(...data.explicabilidad.map(e => Math.abs(e.contribucion)), 0.001);
    for (const e of data.explicabilidad) {
      const pct = Math.abs(e.contribucion) / maxAbs * 100;
      const cls = e.contribucion >= 0 ? 'pos' : 'neg';
      const name = e.variable.replace('delta_feat_', '').replace('feat_', '');
      chart.innerHTML += `<div class="bar-row">
        <div class="bar-label" title="${e.variable}">${name}</div>
        <div class="bar-track">
          <div class="bar-fill ${cls}" style="width:${pct}%">${e.contribucion.toFixed(2)} ${e.direccion}</div>
        </div>
      </div>`;
    }
  }

  // Tabla comparativa
  if (currentMode === 'calibrado' && currentData && currentData.ventanas) {
    buildCompareTable();
  }
}

function showCalibTable(ventanas) {
  const card = document.getElementById('card-calib-table');
  card.style.display = 'block';
  const content = document.getElementById('calib-table-content');
  let html = '<table><tr><th>#</th><th>PAS (mmHg)</th><th>PAT (ms)</th><th>FC (lpm)</th><th>Rol</th></tr>';
  const n = Math.min(ventanas.length, 5);
  for (let i = 0; i < n; i++) {
    const v = ventanas[i];
    const sbp = v.sbp_mmhg ? parseFloat(v.sbp_mmhg).toFixed(1) : '—';
    const pat = v.feat_pat_pico_media_ms ? parseFloat(v.feat_pat_pico_media_ms).toFixed(1) : '—';
    const fc = v.feat_ecg_picos_lpm ? parseFloat(v.feat_ecg_picos_lpm).toFixed(0) : '—';
    const rol = i < 3 ? '<span class="status-badge badge-yellow">Calibración</span>'
                     : '<span class="status-badge badge-green">Evaluación</span>';
    html += `<tr><td>${i+1}</td><td>${sbp}</td><td>${pat}</td><td>${fc}</td><td>${rol}</td></tr>`;
  }
  html += '</table>';
  content.innerHTML = html;
}

function buildCompareTable() {
  const container = document.getElementById('tabla-comparativa');
  if (!currentData || !currentData.ventanas) { container.innerHTML = '<p>No hay datos.</p>'; return; }
  const vs = currentData.ventanas;
  const keys = ['sbp_mmhg','feat_pat_pico_media_ms','feat_ecg_picos_lpm','feat_hrv_mean_nn_ms','feat_hrv_rmssd_ms','sqi_composite'];
  const labels = ['PAS real (mmHg)','PAT pico (ms)','FC ECG (lpm)','MeanNN (ms)','RMSSD (ms)','SQI compuesto'];
  let html = '<table><tr><th>Variable</th>';
  const n = Math.min(vs.length, 4);
  for (let i = 0; i < n; i++) html += `<th>${i < 3 ? 'Calib. '+(i+1) : 'Objetivo'}</th>`;
  html += '</tr>';
  for (let j = 0; j < keys.length; j++) {
    html += `<tr><td style="text-align:left; font-weight:600;">${labels[j]}</td>`;
    for (let i = 0; i < n; i++) {
      const v = vs[i][keys[j]];
      html += `<td>${v != null && isFinite(v) ? parseFloat(v).toFixed(1) : '—'}</td>`;
    }
    html += '</tr>';
  }
  html += '</table>';
  container.innerHTML = html;
}

// =========================================================================
// Dibujar señales con picos R, picos PPG e intervalos PAT
// =========================================================================
function drawSignal(canvasId, data, color, picos = null, peakColor = '#e53e3e', peakType = 'R', patPares = null) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !data) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width = (canvas.offsetWidth || 600) * 2;
  const h = canvas.height = 300;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#1a202c';
  ctx.fillRect(0, 0, w, h);

  // Grid
  ctx.strokeStyle = '#2d3748'; ctx.lineWidth = 0.5;
  for (let i = 0; i < 10; i++) {
    const x = (i / 10) * w;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  for (let i = 0; i < 4; i++) {
    const y = (i / 4) * h;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }

  const min = Math.min(...data), max = Math.max(...data);
  const range = max - min || 1;
  const pad = 26;
  const toX = idx => (idx / data.length) * w;
  const toY = val => h - pad - ((val - min) / range) * (h - 2*pad);

  // Sombreado de intervalos PAT si están presentes
  if (patPares && patPares.length) {
    ctx.fillStyle = 'rgba(236, 201, 75, 0.16)';
    for (const par of patPares) {
      const x1 = toX(par.r_idx), x2 = toX(par.ppg_idx);
      ctx.fillRect(x1, 0, Math.max(2, x2 - x1), h - 22);
    }
    if (peakType === 'PPG') {
      const mediaPat = patPares.reduce((a, b) => a + b.pat_ms, 0) / patPares.length;
      ctx.fillStyle = '#ecc94b'; ctx.font = 'bold 20px sans-serif';
      ctx.fillText(`PAT medio: ${mediaPat.toFixed(1)} ms (${patPares.length} latidos)`, 16, 26);
    }
  }

  ctx.strokeStyle = color; ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let i = 0; i < data.length; i++) {
    const x = toX(i), y = toY(data[i]);
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Dibujar picos detectados
  if (picos && picos.length) {
    ctx.fillStyle = peakColor;
    for (const idx of picos) {
      if (idx < 0 || idx >= data.length) continue;
      const x = toX(idx), y = toY(data[idx]);
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Time axis
  ctx.fillStyle = '#a0aec0'; ctx.font = '18px sans-serif';
  for (let s = 0; s <= 10; s += 2) {
    ctx.fillText(s + 's', (s/10)*w + 4, h - 4);
  }
}

// =========================================================================
// Estado del sistema
// =========================================================================
async function loadEstado() {
  try {
    const res = await fetch('/api/estado');
    const data = await res.json();
    const el = document.getElementById('estado-info');
    el.innerHTML = `
      <div class="info-row"><span class="k">Estado</span><span class="v" style="color:var(--success);">● Operativo</span></div>
      <div class="info-row"><span class="k">Pacientes</span><span class="v">${data.datos?.n_pacientes || '—'}</span></div>
      <div class="info-row"><span class="k">Ventanas totales</span><span class="v">${data.datos?.n_ventanas || '—'}</span></div>
      <div class="info-row"><span class="k">Features</span><span class="v">${data.esquema_variables?.total_features || '—'}</span></div>
      <div class="info-row"><span class="k">Frecuencia</span><span class="v">${data.esquema_variables?.fs_hz || 125} Hz</span></div>
      <div class="info-row"><span class="k">Target</span><span class="v">${data.esquema_variables?.target || 'sbp_mmhg'}</span></div>
    `;
    // Métricas de referencia
    if (data.metricas_referencia && data.metricas_referencia.modelo) {
      const m = data.metricas_referencia.modelo;
      const tb = document.getElementById('tabla-metricas-ref');
      const rows = [
        ['AUC (ROC)', m.ventana?.auc, m.paciente?.auc],
        ['F1-Score', m.ventana?.f1, m.paciente?.f1],
        ['Precisión', m.ventana?.prec, m.paciente?.prec],
        ['Recall', m.ventana?.rec, m.paciente?.rec],
        ['Exactitud', m.ventana?.acc, m.paciente?.acc],
        ['Exactitud Bal.', m.ventana?.bal_acc, m.paciente?.bal_acc],
      ];
      for (const [lbl, v, p] of rows) {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td style="text-align:left; font-weight:600;">${lbl}</td>
          <td>${v != null ? v.toFixed(4) : '—'}</td>
          <td style="font-weight:700; color:var(--primary-dark);">${p != null ? p.toFixed(4) : '—'}</td>`;
        tb.appendChild(tr);
      }
    }
    // Figuras
    const figs = ['roc_curva_calibrado.png','pr_curva_calibrado.png','bland_altman_calibrado.png',
                  'dispersion_pas_calibrado.png','matriz_confusion_calibrado.png','tabla_metricas_calibrado.png'];
    const grid = document.getElementById('figuras-grid');
    for (const f of figs) {
      grid.innerHTML += `<a href="/api/figuras/${f}" target="_blank" style="text-decoration:none;">
        <img src="/api/figuras/${f}" style="width:100%; border-radius:6px; border:1px solid var(--border);"
             alt="${f}" title="${f}" onerror="this.style.display='none'">
      </a>`;
    }
  } catch (e) {
    document.getElementById('estado-info').innerHTML = `<span style="color:var(--danger);">❌ Error de conexión</span>`;
  }
}

// Init
loadEstado();
</script>
</body>
</html>
"""


def main():
    os.chdir(str(RAIZ))
    print("=" * 70)
    print("  AASIM — Sistema de Estimación Continua de Presión Arterial")
    print("  Interfaz Web + API REST")
    print("=" * 70)
    print(f"  Proyecto raíz: {RAIZ}")
    print(f"  Servidor:      http://127.0.0.1:{PUERTO}")
    print(f"  {DECLARACION}")
    print("=" * 70)
    print()
    print("[*] Precargando modelos en segundo plano...")

    def _precarga():
        try:
            _cargar_abt()
            print("[+] ABT cargada correctamente.")
            _cargar_modelo_calibrado()
            print("[+] Modelo calibrado (Ridge Delta-PAS) listo.")
            _cargar_modelo_poblacional()
            print("[+] Modelo poblacional listo.")
        except Exception as e:
            print(f"[!] Error en precarga: {e}")

    threading.Thread(target=_precarga, daemon=True).start()

    def _abrir_navegador():
        import time
        time.sleep(1.5)
        webbrowser.open(f"http://127.0.0.1:{PUERTO}")

    threading.Thread(target=_abrir_navegador, daemon=True).start()

    server = HTTPServer(("127.0.0.1", PUERTO), AASIMHandler)
    print(f"\n[*] Servidor escuchando en http://127.0.0.1:{PUERTO}")
    print("[*] Presione Ctrl+C para detener.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Servidor detenido.")
        server.server_close()


if __name__ == "__main__":
    main()
