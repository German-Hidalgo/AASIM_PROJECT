from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.config_fase4 import (
    DECLARACION_REGULATORIA,
    ConfigFase4,
    EntradaFaltanteError,
    cargar_abt_fase4,
    cargar_json,
    cargar_oof,
    cargar_test,
    escalon_seleccionado,
    guardar_figura,
    guardar_json,
    plt_sin_pantalla,
)
from src.modeling.config import _ROOT

PATRON_ID = re.compile(rb"(?<![0-9A-Za-z])p0\d{5}(?![0-9A-Za-z])")
RAICES_ESCANEO: tuple[str, ...] = ("results", "reports", "build/modelos", "figures", "slides")
EXTENSIONES_TEXTO = {".csv", ".json", ".md", ".tex", ".txt", ".svg"}
RAICES_PNG: tuple[str, ...] = ("results", "reports", "figures", "slides", "src/Pruebas_jupyter")
K_ANONIMATO: int = 5
SNRS_DB: tuple[float, ...] = (20.0, 10.0, 5.0)
N_VENTANAS_SENAL: int = 200
AUMENTO_MAE_MAX: float = 0.30
PAT_10MS_MAX_MMHG: float = 10.0


def buscar_allow_pickle(raiz: Path = _ROOT / "src") -> list[str]:
    patron = re.compile(r"allow_pickle\s*=\s*True")
    hallazgos = []
    for f in sorted(Path(raiz).rglob("*.py")):
        if "Pruebas_jupyter" in f.parts or "__pycache__" in f.parts:
            continue
        if patron.search(f.read_text(encoding="utf-8", errors="ignore")):
            hallazgos.append(str(f.relative_to(_ROOT)) if f.is_relative_to(_ROOT) else str(f))
    return hallazgos


def revisar_seguridad(cfg: ConfigFase4) -> dict[str, Any]:
    from src.serving.empaquetar import ultima_version
    from src.serving.inferencia import IntegridadError, ModeloAASIM

    out: dict[str, Any] = {
        "uv_lock_existe": (_ROOT / "uv.lock").is_file(),
        "allow_pickle_en_src": buscar_allow_pickle(),
        "documental": "El artefacto solo se carga desde rutas propias, nunca desde una subida de usuario.",
    }
    version = ultima_version(cfg.modelos_dir)
    if version is None:
        out["artefacto"] = "pendiente: corra --fase 4 --pasos empaquetar"
        return out
    d = cfg.modelos_dir / version
    try:
        m = ModeloAASIM.cargar(d)
        out["artefacto"] = {
            "version": version,
            "integridad_ok": True,
            "uv_lock_en_manifiesto": bool(m.manifiesto.get("sha256_uv_lock")),
            "esquema_valida_entradas": bool(m.esquema_entrada.get("required")),
        }
    except IntegridadError as exc:
        out["artefacto"] = {"version": version, "integridad_ok": False, "error": str(exc)}
    return out


def escanear_ids(
    raices: tuple[str, ...] = RAICES_ESCANEO, raiz: Path = _ROOT
) -> list[str]:
    hallazgos = []
    for r in raices:
        base = Path(raiz) / r
        if not base.exists():
            continue
        for f in base.rglob("*"):
            if (
                f.is_file()
                and f.suffix.lower() in EXTENSIONES_TEXTO
                and PATRON_ID.search(f.read_bytes())
            ):
                hallazgos.append(f.relative_to(raiz).as_posix())
    return sorted(hallazgos)


def _git(*args: str) -> tuple[int, str]:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=_ROOT, check=False)
    except OSError:
        return 1, ""
    return r.returncode, r.stdout


def fecha_anonimizacion() -> float | None:
    for ruta in ("src/ingestion/pulsedb_catalog.py", "src/ingestion"):
        code, out = _git("log", "-1", "--format=%ct", "--", ruta)
        if code == 0 and out.strip():
            return float(out.strip())
    return None


def pngs_para_revision(fecha: float | None) -> list[str]:
    out = []
    for r in RAICES_PNG:
        base = _ROOT / r
        if not base.exists():
            continue
        for f in base.rglob("*.png"):
            if fecha is None or f.stat().st_mtime < fecha:
                out.append(str(f.relative_to(_ROOT)))
    return sorted(out)


def revisar_git_privacidad() -> dict[str, Any]:
    rutas = ("data/metadata/tabla_correspondencia_RESTRINGIDA.csv", "data/processed/x")
    ignoradas = {r: _git("check-ignore", "-q", r)[0] == 0 for r in rutas}
    _, versionados = _git("ls-files", "data/processed", "data/metadata/tabla_correspondencia_RESTRINGIDA.csv")
    versionados_l = [v for v in versionados.splitlines() if v.strip() and not v.endswith(".gitkeep")]
    return {
        "en_gitignore": {"tabla_correspondencia": ignoradas[rutas[0]], "data_processed": ignoradas[rutas[1]]},
        "versionados_indebidos": versionados_l,
        "ok": all(ignoradas.values()) and not versionados_l,
    }


def k_anonimato(df: pd.DataFrame, k: int = K_ANONIMATO) -> dict[str, Any]:
    from src.evaluation.explicabilidad import BINS_EDAD, ETIQUETAS_EDAD

    cols = [c for c in ("biological_sex", "age", "source") if c in df.columns]
    if not cols:
        return {"estado": "sin columnas demográficas"}
    p = df.groupby("subject_id")[cols].first()
    if "age" in p.columns:
        p["age"] = pd.cut(p["age"], BINS_EDAD, labels=ETIQUETAS_EDAD, right=False).astype(str)
    conteo = p.groupby(cols).size().reset_index(name="n_pacientes")
    pequenas = conteo[conteo["n_pacientes"] < k]
    return {
        "k": k,
        "n_combinaciones": len(conteo),
        "combinaciones_menores_k": len(pequenas),
        "nota": "Las tablas publicables suprimen las celdas con < 5 pacientes.",
    }


def _modelo_train(cfg: ConfigFase4, abt: pd.DataFrame, escalon: str):
    from src.modeling.escalera_modelos import ajustar_escalon

    train = abt[abt["split"] == "train"]
    return ajustar_escalon(escalon, train, target=cfg.fase3.target, semilla=cfg.semilla, verbose=False)


def perturbar_features(modelo: Any, val: pd.DataFrame, semilla: int) -> dict[str, Any]:
    from src.modeling.escalera_modelos import predecir_escalon

    base = predecir_escalon(modelo, val)
    out: dict[str, Any] = {}
    cols_pat = [c for c in modelo.columnas if c.startswith("feat_pat_") and c.endswith("media_ms")]
    for d in (5, 10, 20):
        if not cols_pat:
            break
        for signo in (+1, -1):
            v = val.copy()
            v[cols_pat] = v[cols_pat] + signo * d
            dp = predecir_escalon(modelo, v) - base
            out[f"pat_{'+' if signo > 0 else '-'}{d}ms"] = {
                "delta_pred_medio": float(dp.mean()),
                "delta_pred_abs_medio": float(np.abs(dp).mean()),
            }
    cols_fc = [c for c in modelo.columnas if "lpm" in c or c.endswith("hr_bpm")]
    for d in (5, 10):
        if not cols_fc:
            break
        for signo in (+1, -1):
            v = val.copy()
            v[cols_fc] = v[cols_fc] + signo * d
            dp = predecir_escalon(modelo, v) - base
            out[f"fc_{'+' if signo > 0 else '-'}{d}lpm"] = {
                "delta_pred_medio": float(dp.mean()),
                "delta_pred_abs_medio": float(np.abs(dp).mean()),
            }
    rng = np.random.default_rng(semilla)
    de = val[modelo.columnas].apply(pd.to_numeric, errors="coerce").std()
    for nivel in (0.1, 0.2, 0.3, 0.4, 0.5):
        v = val.copy()
        ruido = rng.normal(size=(len(v), len(modelo.columnas))) * (nivel * de.to_numpy())[None, :]
        v[modelo.columnas] = v[modelo.columnas].apply(pd.to_numeric, errors="coerce").to_numpy() + ruido
        dp = predecir_escalon(modelo, v) - base
        out[f"ruido_{nivel:.1f}de"] = {"delta_pred_abs_medio": float(np.abs(dp).mean())}
    pat10 = max(
        (out[k]["delta_pred_abs_medio"] for k in ("pat_+10ms", "pat_-10ms") if k in out), default=None
    )
    out["alerta_pat_inestable"] = bool(pat10 is not None and pat10 > PAT_10MS_MAX_MMHG)
    return out


def _ruido_snr(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    p = np.mean((x - x.mean()) ** 2)
    return x + rng.normal(0.0, np.sqrt(p / 10 ** (snr_db / 10)), x.size)


def _deriva(x: np.ndarray, fs: float, amp_rel: float = 0.5, f_hz: float = 0.3) -> np.ndarray:
    t = np.arange(x.size) / fs
    return x + amp_rel * np.std(x) * np.sin(2 * np.pi * f_hz * t)


def _movimiento(x: np.ndarray, fs: float, rng: np.random.Generator, n: int = 4) -> np.ndarray:
    y = x.copy()
    ancho = int(0.3 * fs)
    for c in rng.integers(0, max(1, x.size - ancho), size=n):
        y[c : c + ancho] += rng.choice([-1, 1]) * 3 * np.std(x) * np.hanning(ancho)
    return y


def perturbar_senales(
    cfg: ConfigFase4,
    modelo: Any,
    val_ids: list[str],
    semilla: int,
    abt: pd.DataFrame | None = None,
) -> dict[str, Any] | str:
    from src.modeling.escalera_modelos import predecir_escalon
    from src.serving.inferencia import features_de_ventana

    if abt is None:
        from src.modeling.abt import cargar_abt

        abt = cargar_abt(cfg.fase3.abt_dir)
    demo = (
        abt.assign(subject_id=abt["subject_id"].astype(str))
        .drop_duplicates("subject_id")
        .set_index("subject_id")[["age", "biological_sex"]]
    )
    rng = np.random.default_rng(semilla)
    ventanas = []
    sin_demografia = 0
    for sid in val_ids:
        if str(sid) not in demo.index:
            sin_demografia += 1
            continue
        ruta = cfg.splits_dir / "val" / sid / "senales.npz"
        if not ruta.is_file():
            continue
        edad = float(demo.loc[str(sid), "age"])
        sexo = str(demo.loc[str(sid), "biological_sex"])
        with np.load(ruta, allow_pickle=False) as z:
            for j in range(z["ecg"].shape[0]):
                if int(z["quality_flag"][j]) == 0:
                    ventanas.append((z["ecg"][j].astype(float), z["ppg"][j].astype(float),
                                     float(z["sbp_mmhg"][j]), edad, sexo))
        if len(ventanas) >= N_VENTANAS_SENAL:
            break
    if not ventanas:
        return "pendiente: no hay senales.npz de val en data/splits"
    ventanas = ventanas[:N_VENTANAS_SENAL]
    fs = 125.0

    def _evaluar(transf) -> dict[str, float]:
        filas, ys = [], []
        for ecg, ppg, y, edad, sexo in ventanas:
            e, p = transf(ecg, ppg)
            filas.append(features_de_ventana(e, p, fs, edad=edad, sexo=sexo))
            ys.append(y)
        df = pd.DataFrame(filas)
        y = np.asarray(ys)
        acept = (df["quality_flag"] == 0).to_numpy()
        mae = float("nan")
        if acept.any():
            pred = predecir_escalon(modelo, df.loc[acept])
            mae = float(np.mean(np.abs(pred - y[acept])))
        return {"pct_rechazadas": float(1 - acept.mean()), "mae_aceptadas": mae, "n": len(df)}

    out: dict[str, Any] = {"limpia": _evaluar(lambda e, p: (e, p))}
    out["sin_demografia"] = sin_demografia
    for snr in SNRS_DB:
        out[f"ecg_ruido_{int(snr)}db"] = _evaluar(lambda e, p, s=snr: (_ruido_snr(e, s, rng), p))
        out[f"ppg_ruido_{int(snr)}db"] = _evaluar(lambda e, p, s=snr: (e, _ruido_snr(p, s, rng)))
    out["ecg_deriva_0.3hz"] = _evaluar(lambda e, p: (_deriva(e, fs), p))
    out["ppg_deriva_0.3hz"] = _evaluar(lambda e, p: (e, _deriva(p, fs)))
    out["ecg_movimiento"] = _evaluar(lambda e, p: (_movimiento(e, fs, rng), p))
    out["ppg_movimiento"] = _evaluar(lambda e, p: (e, _movimiento(p, fs, rng)))
    base = out["limpia"]["mae_aceptadas"]
    riesgos = []
    for canal in ("ecg", "ppg"):
        m10 = out[f"{canal}_ruido_10db"]["mae_aceptadas"]
        if np.isfinite(base) and np.isfinite(m10) and base > 0 and (m10 - base) / base > AUMENTO_MAE_MAX:
            riesgos.append(f"{canal}: el MAE de las aceptadas sube {100 * (m10 - base) / base:.0f} % a 10 dB")
    out["riesgos"] = riesgos
    return out


def cortes_psi(ref: np.ndarray, n_bins: int = 10) -> np.ndarray:
    ref = np.asarray(ref, float)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        return np.array([-np.inf, np.inf])
    cortes = np.unique(np.nanquantile(ref, np.linspace(0, 1, n_bins + 1)))
    if cortes.size < 2:
        return np.array([-np.inf, np.inf])
    cortes[0], cortes[-1] = -np.inf, np.inf
    return cortes


def psi_con_cortes(
    cortes: Any, actual: np.ndarray, proporciones_ref: Any | None = None
) -> float:
    cortes = np.asarray(cortes, float).copy()
    act = np.asarray(actual, float)
    act = act[np.isfinite(act)]
    if act.size == 0 or cortes.size < 2:
        return float("nan")
    cortes[0], cortes[-1] = -np.inf, np.inf
    n_bins = cortes.size - 1
    p = (
        np.full(n_bins, 1.0 / n_bins)
        if proporciones_ref is None
        else np.asarray(proporciones_ref, float)
    )
    if p.size != n_bins:
        raise ValueError(f"proporciones_ref tiene {p.size} bins; los cortes, {n_bins}.")
    q = np.histogram(act, cortes)[0] / act.size
    p, q = np.clip(p, 1e-6, None), np.clip(q, 1e-6, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi(ref: np.ndarray, act: np.ndarray, n_bins: int = 10) -> float:
    ref = np.asarray(ref, float)
    ref = ref[np.isfinite(ref)]
    act = np.asarray(act, float)
    if ref.size == 0 or not np.isfinite(act).any():
        return float("nan")
    cortes = cortes_psi(ref, n_bins)
    if cortes.size < 3:
        return 0.0
    p = np.histogram(ref, cortes)[0] / ref.size
    return psi_con_cortes(cortes, act, p)


def referencia_drift(train: pd.DataFrame, cols: list[str], n_bins: int = 10) -> dict[str, Any]:
    ref: dict[str, Any] = {}
    for c in cols:
        x = pd.to_numeric(train[c], errors="coerce").to_numpy(float)
        x = x[np.isfinite(x)]
        cortes = cortes_psi(x, n_bins)
        ref[c] = {
            "cuantiles": np.quantile(x, np.linspace(0, 1, n_bins + 1)).tolist() if x.size else [],
            "cortes": [None if not np.isfinite(v) else float(v) for v in cortes],
            "proporciones": (np.histogram(x, cortes)[0] / x.size).tolist() if x.size else [],
            "n": int(x.size),
            "media": float(x.mean()) if x.size else None,
            "de": float(x.std(ddof=1)) if x.size > 1 else None,
        }
    return {"n_bins": n_bins, "metrica": "PSI", "umbrales": {"estable": 0.1, "moderado": 0.25}, "features": ref}


def psi_por_feature(abt: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    tr = abt[abt["split"] == "train"]
    filas = []
    for c in cols:
        fila = {"feature": c}
        for part in ("val", "test"):
            d = abt[abt["split"] == part]
            fila[f"psi_train_{part}"] = psi(pd.to_numeric(tr[c], errors="coerce"), pd.to_numeric(d[c], errors="coerce")) if len(d) else None
        filas.append(fila)
    return pd.DataFrame(filas)


def fuera_de_fuente(cfg: ConfigFase4, dev: pd.DataFrame, escalon: str, oof_sel: pd.DataFrame) -> dict[str, Any]:
    from src.modeling.escalera_modelos import ajustar_escalon, predecir_escalon
    from src.modeling.validacion_cruzada import mae_por_paciente

    if "source" not in dev.columns or dev["source"].nunique() < 2:
        return {"estado": "una sola fuente en dev"}
    out = {}
    for origen, destino in (("MIMIC", "VitalDB"), ("VitalDB", "MIMIC")):
        tr, te = dev[dev["source"] == origen], dev[dev["source"] == destino]
        if tr.empty or te.empty:
            continue
        m = ajustar_escalon(escalon, tr, target=cfg.fase3.target, semilla=cfg.semilla, verbose=False)
        mae_fuera = mae_por_paciente(te[cfg.fase3.target].to_numpy(float), predecir_escalon(m, te), te["subject_id"].astype(str).to_numpy())
        intra = oof_sel[oof_sel["source"] == destino]
        mae_intra = (
            mae_por_paciente(intra["y_true"].to_numpy(), intra["y_pred"].to_numpy(), intra["subject_id"].to_numpy())
            if len(intra)
            else float("nan")
        )
        out[f"{origen}->{destino}"] = {
            "mae_fuera_de_fuente": mae_fuera,
            "mae_intra_fuente_oof": mae_intra,
            "brecha_mmhg": mae_fuera - mae_intra,
        }
    return out


def validacion_adversarial(dev: pd.DataFrame, cols: list[str], semilla: int) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    if "source" not in dev.columns or dev["source"].nunique() < 2:
        return {"estado": "una sola fuente en dev"}
    from lightgbm import LGBMClassifier

    X = dev[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y = (dev["source"] == "VitalDB").astype(int).to_numpy()
    g = dev["subject_id"].astype(str).to_numpy()
    prob = np.zeros(len(y))
    ganancia = np.zeros(len(cols))
    for tr, te in GroupKFold(n_splits=min(5, len(np.unique(g)))).split(X, y, g):
        clf = LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, random_state=semilla, verbose=-1)
        clf.fit(X[tr], y[tr])
        prob[te] = clf.predict_proba(X[te])[:, 1]
        ganancia += clf.booster_.feature_importance(importance_type="gain")
    auc = float(roc_auc_score(y, prob))
    orden = np.argsort(ganancia)[::-1][:10]
    return {
        "auc": auc,
        "interpretacion": "dominios parecidos" if auc < 0.6 else ("dominios distintos" if auc > 0.8 else "diferencia moderada"),
        "features_mas_discriminantes": [{"feature": cols[i], "ganancia": float(ganancia[i])} for i in orden],
    }


def figura_psi(t: pd.DataFrame, ruta: Path, top: int = 20):
    if t.empty:
        return None
    plt = plt_sin_pantalla()
    t = t.assign(
        **{c: pd.to_numeric(t[c], errors="coerce") for c in ("psi_train_val", "psi_train_test")}
    )
    col = "psi_train_test" if t["psi_train_test"].notna().any() else "psi_train_val"
    t = t.dropna(subset=[col])
    if t.empty:
        return None
    t = t.sort_values(col, ascending=False).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(t))))
    ax.barh(t["feature"], t[col], color="#DD8452")
    for x in (0.1, 0.25):
        ax.axvline(x, ls="--", color="gray", lw=1)
    ax.set_xlabel(col.replace("_", " "))
    ax.set_title("PSI por feature (línea base de drift)")
    ax.tick_params(axis="y", labelsize=7)
    return guardar_figura(fig, ruta)


def figura_robustez_senal(r: dict[str, Any], ruta: Path):
    plt = plt_sin_pantalla()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for canal, est in (("ecg", "o-"), ("ppg", "s--")):
        snr = list(SNRS_DB)
        rech = [r[f"{canal}_ruido_{int(s)}db"]["pct_rechazadas"] for s in snr]
        mae = [r[f"{canal}_ruido_{int(s)}db"]["mae_aceptadas"] for s in snr]
        a1.plot(snr, rech, est, label=canal.upper())
        a2.plot(snr, mae, est, label=canal.upper())
    a1.axhline(r["limpia"]["pct_rechazadas"], color="k", lw=1, ls=":", label="limpia")
    a2.axhline(r["limpia"]["mae_aceptadas"], color="k", lw=1, ls=":", label="limpia")
    for a in (a1, a2):
        a.invert_xaxis()
        a.set_xlabel("SNR (dB)")
        a.legend(fontsize=8)
    a1.set_ylabel("% rechazadas por la compuerta")
    a2.set_ylabel("MAE de las aceptadas (mmHg)")
    return guardar_figura(fig, ruta)


def figura_dominio(fd: dict[str, Any], ruta: Path):
    filas = {k: v for k, v in fd.items() if isinstance(v, dict) and "mae_fuera_de_fuente" in v}
    if not filas:
        return None
    plt = plt_sin_pantalla()
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(filas))
    ax.bar(x - 0.2, [v["mae_intra_fuente_oof"] for v in filas.values()], 0.4, label="Intra-fuente (OOF)")
    ax.bar(x + 0.2, [v["mae_fuera_de_fuente"] for v in filas.values()], 0.4, label="Fuera de fuente")
    ax.set_xticks(x, list(filas))
    ax.set_ylabel("MAE por paciente (mmHg)")
    ax.set_title("Cambio de dominio UCI <-> quirófano")
    ax.legend(fontsize=8)
    return guardar_figura(fig, ruta)


def _num(x: Any, fmt: str = ".2f") -> str:
    return format(x, fmt) if isinstance(x, int | float) and x == x else "pendiente"


def matriz_riesgos(res: dict[str, Any], cfg: ConfigFase4) -> list[dict[str, Any]]:
    tec = cargar_json(cfg.out_dir / "validez_tecnica.json") or {}
    expl = cargar_json(cfg.out_dir / "explicabilidad.json") or {}
    pend_alta = None
    for f in (expl.get("criticos", {}).get("dev", {}) or {}).get("error_vs_pas", []) or []:
        if f.get("pas_real_desde", 0) >= 160:
            pend_alta = f.get("error_medio")
            break
    rob = res.get("robustez", {}).get("senal")
    rob_txt = "; ".join(rob.get("riesgos", [])) if isinstance(rob, dict) else "pendiente"
    dom = res.get("dominio", {}).get("fuera_de_fuente", {})
    brechas = [v.get("brecha_mmhg") for v in dom.values() if isinstance(v, dict)]
    adv = res.get("dominio", {}).get("adversarial", {}).get("auc")
    priv = res.get("privacidad", {})
    k_anon = priv.get("k_anonimato", {})
    pac = (tec.get("desempeno", {}).get("dev_oof", {}).get("por_paciente", {}) or {}).get("mae_paciente", {})
    return [
        {"riesgo": "Uso diagnóstico fuera de alcance", "categoria": "Regulatorio", "p": 2, "s": 3,
         "evidencia": f"MAE paciente OOF {_num(pac.get('est'))} mmHg; prueba de concepto",
         "mitigacion": "Declaración regulatoria en todas las salidas; model card con usos no previstos",
         "responsable": "Hidalgo", "estado": "mitigado parcialmente"},
        {"riesgo": "Subestimación de la HTA severa", "categoria": "Clínico", "p": 3, "s": 3,
         "evidencia": f"error medio a PAS >= 160: {_num(pend_alta)} mmHg (regresión a la media)",
         "mitigacion": "Corte de tamizaje con sensibilidad >= 0.90; confirmación con manguito",
         "responsable": "Rocha", "estado": "abierto"},
        {"riesgo": "Señal ruidosa que pasa la compuerta", "categoria": "Robustez", "p": 2, "s": 2,
         "evidencia": rob_txt or "sin aumento > 30 % del MAE a 10 dB",
         "mitigacion": "Compuerta SQI; advertencia fuera de rango de entrenamiento",
         "responsable": "Rocha", "estado": "abierto" if rob_txt and rob_txt != "pendiente" else "vigilado"},
        {"riesgo": "Cambio de dominio UCI -> quirófano -> ambulatorio", "categoria": "Dominio", "p": 3, "s": 3,
         "evidencia": f"brechas fuera de fuente {', '.join(_num(b) for b in brechas) or 'pendiente'} mmHg; AUC adversarial {_num(adv)}",
         "mitigacion": "No usar fuera de UCI/quirófano; monitoreo de drift (PSI) en la Fase 5",
         "responsable": "Rocha", "estado": "abierto"},
        {"riesgo": "Reidentificación", "categoria": "Privacidad", "p": 1, "s": 3,
         "evidencia": f"IDs originales encontrados: {len(priv.get('ids_encontrados', []))}; combinaciones < 5 pacientes: {k_anon.get('combinaciones_menores_k', 'pendiente')}",
         "mitigacion": "Solo SUBJ-xxxxx; supresión de celdas < 5; tabla de correspondencia fuera de git",
         "responsable": "Hidalgo", "estado": "mitigado" if not priv.get("ids_encontrados") else "abierto"},
        {"riesgo": "Artefacto alterado", "categoria": "Seguridad", "p": 1, "s": 3,
         "evidencia": str((res.get("seguridad", {}).get("artefacto") or "pendiente")),
         "mitigacion": "sha256 por archivo verificado antes de cargar; joblib solo desde rutas propias",
         "responsable": "Rocha", "estado": "mitigado"},
        {"riesgo": "Desviación entre entrenamiento e inferencia", "categoria": "Ingeniería", "p": 2, "s": 2,
         "evidencia": "modo de extremo a extremo reutiliza process_window + extraer_ecg_ppg (test automático)",
         "mitigacion": "Mismas funciones de features; esquema de entrada con rangos de train",
         "responsable": "Rocha", "estado": "mitigado"},
        {"riesgo": "Falta de diversidad (edad y etnia)", "categoria": "Equidad", "p": 3, "s": 2,
         "evidencia": "PulseDB no registra etnia; equidad por edad/sexo/fuente en explicabilidad.json",
         "mitigacion": "Declarar la limitación; validar en cohortes diversas antes de cualquier uso",
         "responsable": "Hidalgo", "estado": "abierto"},
    ]


def escribir_matriz_md(filas: list[dict[str, Any]], ruta: Path) -> Path:
    lineas = [
        "# Matriz de riesgos — Fase 4 AASIM",
        "",
        f"> {DECLARACION_REGULATORIA}",
        "",
        "Probabilidad y severidad en escala 1–3. La evidencia sale de los JSON de la Fase 4.",
        "",
        "| Riesgo | Categoría | P | S | Evidencia | Mitigación | Responsable | Estado |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in filas:
        lineas.append(
            f"| {f['riesgo']} | {f['categoria']} | {f['p']} | {f['s']} | {f['evidencia']} | "
            f"{f['mitigacion']} | {f['responsable']} | {f['estado']} |"
        )
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta


def ejecutar(cfg: ConfigFase4, con_senal: bool = True) -> dict[str, Any]:
    cfg.preparar()
    oof = cargar_oof(cfg)
    escalon, origen = escalon_seleccionado(cfg, oof, con_origen=True)
    oof_sel = oof[oof["escalon"] == escalon].reset_index(drop=True)
    test = cargar_test(cfg)
    figs = []
    ids = escanear_ids()
    preds = pd.concat([oof_sel] + ([test] if test is not None else []), ignore_index=True)
    res: dict[str, Any] = {
        "escalon": escalon,
        "origen_seleccion": origen,
        "seguridad": revisar_seguridad(cfg),
        "privacidad": {
            "ids_encontrados": ids,
            "pngs_revision_manual": pngs_para_revision(fecha_anonimizacion()),
            "git": revisar_git_privacidad(),
            "k_anonimato": k_anonimato(preds),
        },
    }
    try:
        abt = cargar_abt_fase4(cfg)
    except (FileNotFoundError, ValueError) as exc:
        res["robustez"] = res["dominio"] = f"pendiente: {exc}"
    else:
        dev = abt[abt["split"].isin(["train", "val"])].reset_index(drop=True)
        val = abt[abt["split"] == "val"].reset_index(drop=True)
        if escalon == "1_dummy" or val.empty:
            res["robustez"] = "no aplica (escalón dummy o sin val)"
        else:
            modelo = _modelo_train(cfg, abt, escalon)
            res["robustez"] = {"features": perturbar_features(modelo, val, cfg.semilla)}
            if con_senal:
                sen = perturbar_senales(
                    cfg, modelo, sorted(val["subject_id"].unique()), cfg.semilla, abt=abt
                )
                res["robustez"]["senal"] = sen
                if isinstance(sen, dict):
                    figs.append(figura_robustez_senal(sen, cfg.figura_dir / "robustez_senal.png"))
            res["robustez"]["datos_faltantes"] = "una feature NaN sale rechazada (tests/test_fase4_serving.py)"
        cols = sorted(c for c in abt.columns if c.startswith("feat_"))
        tpsi = psi_por_feature(abt, cols)
        ff = fuera_de_fuente(cfg, dev, escalon, oof_sel) if escalon != "1_dummy" else {"estado": "no aplica"}
        res["dominio"] = {
            "fuera_de_fuente": ff,
            "adversarial": validacion_adversarial(dev, cols, cfg.semilla),
            "psi": tpsi.to_dict(orient="records"),
            "n_features_psi_alto": int(
                (tpsi.filter(like="psi_").apply(pd.to_numeric, errors="coerce").max(axis=1) > 0.25).sum()
            ),
        }
        figs.append(figura_psi(tpsi, cfg.figura_dir / "psi_features.png"))
        figs.append(figura_dominio(ff, cfg.figura_dir / "dominio_fuente.png"))
    res["matriz_riesgos"] = matriz_riesgos(res, cfg)
    res["privacidad_ok"] = (not ids) and bool(res["privacidad"]["git"]["ok"])
    res["figuras"] = [f.name for f in figs if f]
    return res


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso, sha256_archivo

    p = argparse.ArgumentParser(description="Fase 4 - Paso 8: revisión de riesgos")
    p.add_argument("--sin-senal", action="store_true", help="omite la perturbación de señales")
    args = p.parse_args(argv)
    cfg = ConfigFase4()
    try:
        res = ejecutar(cfg, con_senal=not args.sin_senal)
    except EntradaFaltanteError as exc:
        print(f"ERROR: {exc}")
        return 1
    ruta = guardar_json(cfg.out_dir / "riesgos.json", res)
    md = escribir_matriz_md(res["matriz_riesgos"], cfg.out_dir / "riesgos_fase4.md")
    registrar_paso(
        cfg,
        "riesgos",
        {"n_ids_encontrados": len(res["privacidad"]["ids_encontrados"])},
        {"snrs_db": list(SNRS_DB), "k_anonimato": K_ANONIMATO},
        [ruta, md, *[cfg.figura_dir / f for f in res["figuras"]]],
        hash_datos=sha256_archivo(cfg.oof),
    )
    if not res["privacidad_ok"]:
        print("ERROR de privacidad:")
        for f in res["privacidad"]["ids_encontrados"]:
            print(f"  - ID original en {f}")
        for f in res["privacidad"]["git"]["versionados_indebidos"]:
            print(f"  - versionado en git: {f}")
        en_gi = res["privacidad"]["git"]["en_gitignore"]
        for nombre, ok in en_gi.items():
            if not ok:
                print(f"  - falta en .gitignore: {nombre}")
        return 1
    print(f"[riesgos] {ruta} y {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
