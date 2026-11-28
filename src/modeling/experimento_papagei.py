from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import SEMILLA_DEFAULT
from src.modeling.escalera_modelos import (
    ESCALONES,
    _auc_hipertension,
    _verificar_transformacion_robusta,
    ajustar_escalon,
    columnas_escalon,
    estimador_escalon,
    ic_bootstrap_mejora,
    predecir_escalon,
    tabla_predicciones,
)
from src.modeling.validacion_cruzada import (
    UMBRAL_HIPERTENSION,
    mae_por_paciente,
    pesos_por_paciente,
    pliegues_por_paciente,
)

RAIZ = Path(__file__).resolve().parents[2]
N_COMPONENTES = 32
COLS_FM: tuple[str, ...] = tuple(f"feat_fm_pc{i:02d}" for i in range(1, N_COMPONENTES + 1))
ARCHIVO_EMB = RAIZ / "data" / "processed" / "papagei" / "embeddings_papagei_s.npz"
OUT_DIR = RAIZ / "results" / "modeling" / "experimento_papagei"
N_BOOTSTRAP = 2000
MODELOS: dict[str, str] = {
    "1_dummy": ESCALONES["1_dummy"],
    "3_ridge_nucleo": ESCALONES["3_ridge_nucleo"],
    "4_lightgbm_regularizado": ESCALONES["4_lightgbm_regularizado"],
    "6a_ridge_nucleo_mas_fm": "Ridge núcleo + PaPaGei (32 PCs)",
    "6b_lightgbm_mas_fm": "LightGBM regularizado + PaPaGei (32 PCs)",
}
LIMITACION = (
    "PaPaGei se preentrenó sin etiquetas con VitalDB, MIMIC-III y MESA; pudo ver señales "
    "de estos pacientes, pero nunca su presión"
)


def cargar_embeddings(ruta: Path = ARCHIVO_EMB) -> pd.DataFrame:
    with np.load(ruta, allow_pickle=False) as z:
        return pd.DataFrame(
            {
                "subject_id": z["subject_id"].astype(str),
                "win_index": z["win_index"].astype(np.int64),
                "emb": list(z["emb"].astype(np.float32)),
            }
        )


def cruzar_desarrollo(abt: pd.DataFrame, emb: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    base = abt[abt["split"].isin(["train", "val"])].copy()
    assert set(base["split"]) <= {"train", "val"}, "una fila de test llegó al experimento"
    base["subject_id"] = base["subject_id"].astype(str)
    base["win_index"] = base["win_index"].astype(np.int64)
    unido = base.merge(
        emb, on=["subject_id", "win_index"], how="left", validate="1:1", indicator=True
    )
    faltan = unido.loc[unido["_merge"] != "both", ["subject_id", "win_index"]]
    if len(faltan):
        raise ValueError(
            f"{len(faltan)} ventana(s) de desarrollo sin embedding: "
            f"{faltan.head(10).to_records(index=False).tolist()}"
        )
    E = np.stack(unido["emb"].to_numpy()).astype(np.float32)
    base = unido.drop(columns=["emb", "_merge"]).reset_index(drop=True)
    assert not base["split"].eq("test").any()
    return base, E


def pcs_del_pliegue(
    E_tr: np.ndarray, E_te: np.ndarray, semilla: int, n: int = N_COMPONENTES
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    esc = StandardScaler().fit(E_tr)
    pca = PCA(n_components=n, random_state=semilla).fit(esc.transform(E_tr))
    return pca.transform(esc.transform(E_tr)), pca.transform(esc.transform(E_te))


def con_pcs(df: pd.DataFrame, Z: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    for j, c in enumerate(COLS_FM):
        out[c] = Z[:, j]
    return out


def _ridge_mas_fm(df_tr: pd.DataFrame, target: str, semilla: int) -> tuple[Any, Any, list[str]]:
    from src.modeling.pipeline import ajustar, construir_pipeline, transformar

    cols = columnas_escalon("3_ridge_nucleo", df_tr.columns) + list(COLS_FM)
    cols = list(dict.fromkeys(cols))
    pipe = ajustar(construir_pipeline(tuple(cols)), df_tr[cols])
    _verificar_transformacion_robusta(pipe)
    X = transformar(pipe, df_tr[cols]).to_numpy(dtype=float)
    est = estimador_escalon("3_ridge_nucleo", semilla)
    est.fit(
        X,
        df_tr[target].to_numpy(dtype=float),
        sample_weight=pesos_por_paciente(df_tr["subject_id"].astype(str).to_numpy()),
    )
    return pipe, est, cols


def tabla_paciente(oof: pd.DataFrame, escalon: str) -> pd.DataFrame:
    d = oof[oof["escalon"] == escalon]
    g = d.groupby("subject_id")
    return pd.DataFrame(
        {
            "score": g["y_pred"].mean(),
            "y": (g["y_true"].median() >= UMBRAL_HIPERTENSION).astype(int),
        }
    )


def metricas_modelo(oof: pd.DataFrame, escalon: str) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score, roc_curve

    d = oof[oof["escalon"] == escalon]
    pac = tabla_paciente(oof, escalon)
    out: dict[str, Any] = {
        "mae_paciente": mae_por_paciente(
            d["y_true"].to_numpy(), d["y_pred"].to_numpy(), d["subject_id"].to_numpy()
        ),
        "auc_ventana": _auc_hipertension(d["y_true"].to_numpy(), d["y_pred"].to_numpy()),
        "auc_paciente": float("nan"),
        "youden_optimistas": None,
    }
    if pac["y"].nunique() == 2:
        out["auc_paciente"] = float(roc_auc_score(pac["y"], pac["score"]))
        fpr, tpr, umbrales = roc_curve(pac["y"], pac["score"])
        k = int(np.argmax(tpr - fpr))
        pred = (pac["score"] >= umbrales[k]).astype(int)
        tp = int(((pred == 1) & (pac["y"] == 1)).sum())
        fp = int(((pred == 1) & (pac["y"] == 0)).sum())
        fn = int(((pred == 0) & (pac["y"] == 1)).sum())
        tn = int(((pred == 0) & (pac["y"] == 0)).sum())
        sens = tp / (tp + fn) if tp + fn else float("nan")
        prec = tp / (tp + fp) if tp + fp else float("nan")
        out["youden_optimistas"] = {
            "nota": "optimistas: umbral elegido en OOF, solo para comparar",
            "umbral_mmhg": float(umbrales[k]),
            "sensibilidad": sens,
            "especificidad": tn / (tn + fp) if tn + fp else float("nan"),
            "precision": prec,
            "f1": 2 * prec * sens / (prec + sens) if prec + sens else float("nan"),
        }
    return out


def ic_delta_auc_paciente(
    oof: pd.DataFrame, modelo: str, referencia: str,
    n_boot: int = N_BOOTSTRAP, semilla: int = SEMILLA_DEFAULT,
) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score

    a, b = tabla_paciente(oof, modelo), tabla_paciente(oof, referencia)
    comunes = a.index.intersection(b.index)
    y = a.loc[comunes, "y"].to_numpy()
    sa, sb = a.loc[comunes, "score"].to_numpy(), b.loc[comunes, "score"].to_numpy()
    if len(np.unique(y)) < 2:
        return {"diferencia": float("nan"), "ic_inf": float("nan"), "ic_sup": float("nan")}
    rng = np.random.default_rng(semilla)
    difs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        difs.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
    difs_arr = np.asarray(difs)
    return {
        "diferencia": float(roc_auc_score(y, sa) - roc_auc_score(y, sb)),
        "ic_inf": float(np.quantile(difs_arr, 0.025)),
        "ic_sup": float(np.quantile(difs_arr, 0.975)),
        "n_bootstrap_validos": int(difs_arr.size),
        "n_pacientes": int(len(y)),
    }


def evaluar(
    abt: pd.DataFrame,
    emb: pd.DataFrame,
    target: str = "sbp_mmhg",
    n_pliegues: int = 5,
    semilla: int = SEMILLA_DEFAULT,
) -> dict[str, Any]:
    base, E = cruzar_desarrollo(abt, emb)
    sujetos = base["subject_id"].astype(str).to_numpy()
    y = base[target].to_numpy(dtype=float)
    estrato = {s: int(np.median(y[sujetos == s]) >= UMBRAL_HIPERTENSION) for s in set(sujetos)}
    pliegues = pliegues_por_paciente(sujetos, estrato, n_pliegues, semilla)

    filas: list[pd.DataFrame] = []
    n_cols: dict[str, int] = {}
    for i, (tr, te) in enumerate(pliegues):
        df_tr, df_te = base.loc[tr], base.loc[te]
        assert not df_tr["split"].eq("test").any() and not df_te["split"].eq("test").any()
        for id_ in ("1_dummy", "3_ridge_nucleo", "4_lightgbm_regularizado"):
            m = ajustar_escalon(id_, df_tr, target=target, semilla=semilla + i, verbose=False)
            n_cols[id_] = len(m.columnas)
            filas.append(
                tabla_predicciones(df_te, predecir_escalon(m, df_te), id_, target, pliegue=i)
            )

        Z_tr, Z_te = pcs_del_pliegue(E[tr], E[te], semilla)
        tr_fm, te_fm = con_pcs(df_tr, Z_tr), con_pcs(df_te, Z_te)

        m6b = ajustar_escalon(
            "4_lightgbm_regularizado", tr_fm, target=target, semilla=semilla + i, verbose=False
        )
        n_cols["6b_lightgbm_mas_fm"] = len(m6b.columnas)
        print(
            f"[papagei] pliegue {i + 1}: 6b usa {len(m6b.columnas)} columnas "
            f"(4: {n_cols['4_lightgbm_regularizado']} + {N_COMPONENTES})",
            flush=True,
        )
        filas.append(
            tabla_predicciones(
                te_fm, predecir_escalon(m6b, te_fm), "6b_lightgbm_mas_fm", target, pliegue=i
            )
        )

        from src.modeling.pipeline import transformar

        pipe, est, cols = _ridge_mas_fm(tr_fm, target, semilla + i)
        n_cols["6a_ridge_nucleo_mas_fm"] = len(cols)
        pred6a = est.predict(transformar(pipe, te_fm[cols]).to_numpy(dtype=float))
        filas.append(
            tabla_predicciones(te_fm, pred6a, "6a_ridge_nucleo_mas_fm", target, pliegue=i)
        )

    oof = pd.concat(filas, ignore_index=True)
    assert not oof["split"].eq("test").any()

    metricas = {m: metricas_modelo(oof, m) for m in MODELOS}
    for m in MODELOS:
        metricas[m]["n_columnas"] = n_cols.get(m)
        if m != "1_dummy":
            metricas[m]["ic_vs_dummy"] = ic_bootstrap_mejora(
                oof, m, referencia="1_dummy", semilla=semilla
            )
    ic_6a = ic_bootstrap_mejora(oof, "6a_ridge_nucleo_mas_fm", referencia="3_ridge_nucleo",
                                semilla=semilla)
    ic_6b = ic_bootstrap_mejora(oof, "6b_lightgbm_mas_fm",
                                referencia="4_lightgbm_regularizado", semilla=semilla)
    ic_auc = ic_delta_auc_paciente(oof, "6b_lightgbm_mas_fm", "4_lightgbm_regularizado",
                                   semilla=semilla)
    aporta = bool(ic_6b["ic_inf"] > 0 or ic_6a["ic_inf"] > 0 or ic_auc["ic_inf"] > 0)
    return {
        "n_pliegues": n_pliegues,
        "semilla": semilla,
        "n_pacientes": int(len(set(sujetos))),
        "n_ventanas_dev": int(len(base)),
        "n_componentes_pca": N_COMPONENTES,
        "metricas": metricas,
        "ic_6a_vs_3_mae_mmhg": ic_6a,
        "ic_6b_vs_4_mae_mmhg": ic_6b,
        "ic_delta_auc_paciente_6b_menos_4": ic_auc,
        "papagei_aporta": aporta,
        "limitacion": LIMITACION,
        "predicciones_oof": oof,
    }


def _f(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}"


def resumen_md(res: dict[str, Any]) -> str:
    lineas = [
        "# Experimento PaPaGei-S (sin calibración, solo desarrollo)",
        "",
        f"{res['n_pacientes']} pacientes · {res['n_ventanas_dev']} ventanas · "
        f"{res['n_pliegues']} pliegues por paciente (los de la escalera) · "
        f"PCA de {res['n_componentes_pca']} componentes ajustada por pliegue.",
        "",
        "| Modelo | n col. | MAE pac. | Δ vs Dummy [IC 95 %] | AUC ventana | AUC paciente | "
        "Sens.* | Espec.* | Prec.* | F1* |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m, nombre in MODELOS.items():
        r = res["metricas"][m]
        ic = r.get("ic_vs_dummy")
        txt = (
            f"{_f(ic['diferencia_media'], 2)} [{_f(ic['ic_inf'], 2)}; {_f(ic['ic_sup'], 2)}]"
            if ic else "-"
        )
        y = r.get("youden_optimistas") or {}
        lineas.append(
            f"| {nombre} | {r.get('n_columnas') or '-'} | {_f(r['mae_paciente'], 2)} | {txt} | "
            f"{_f(r['auc_ventana'])} | {_f(r['auc_paciente'])} | {_f(y.get('sensibilidad'))} | "
            f"{_f(y.get('especificidad'))} | {_f(y.get('precision'))} | {_f(y.get('f1'))} |"
        )
    a, b, c = (res["ic_6a_vs_3_mae_mmhg"], res["ic_6b_vs_4_mae_mmhg"],
               res["ic_delta_auc_paciente_6b_menos_4"])
    lineas += [
        "",
        "\\* Optimistas: umbral de Youden elegido en OOF, solo para comparar.",
        "",
        "## Aporte de PaPaGei",
        "",
        f"* 6a vs 3 (MAE_3 − MAE_6a, mmHg): {_f(a['diferencia_media'], 2)} "
        f"[{_f(a['ic_inf'], 2)}; {_f(a['ic_sup'], 2)}]",
        f"* 6b vs 4 (MAE_4 − MAE_6b, mmHg): {_f(b['diferencia_media'], 2)} "
        f"[{_f(b['ic_inf'], 2)}; {_f(b['ic_sup'], 2)}]",
        f"* ΔAUC paciente 6b − 4: {_f(c['diferencia'])} [{_f(c['ic_inf'])}; {_f(c['ic_sup'])}]",
        "",
        f"**Decisión: papagei_aporta = {res['papagei_aporta']}** (algún límite inferior > 0).",
        "",
        f"Limitación: {res['limitacion']}.",
    ]
    return "\n".join(lineas) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Experimento PaPaGei-S sin calibración.")
    p.add_argument("--pliegues", type=int, default=5)
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument("--embeddings", type=Path, default=ARCHIVO_EMB)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)

    from src.modeling.abt import cargar_abt
    from src.modeling.config import ConfigFase3

    abt = cargar_abt(ConfigFase3().abt_dir)
    res = evaluar(abt, cargar_embeddings(args.embeddings), n_pliegues=args.pliegues,
                  semilla=args.semilla)
    oof = res.pop("predicciones_oof")
    args.out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(args.out / "predicciones_oof.csv", index=False)
    (args.out / "resumen.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    (args.out / "resumen.md").write_text(resumen_md(res), encoding="utf-8")
    print(resumen_md(res))
    print(f"[papagei] resultados en {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
