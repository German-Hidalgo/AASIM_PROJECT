from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import SEMILLA_DEFAULT, ConfigFase3
from src.modeling.experimento_papagei import (
    LIMITACION,
    N_COMPONENTES,
    cargar_embeddings,
    pcs_del_pliegue,
)
from src.modeling.modo_calibrado import (
    UMBRAL_HTA,
    _ajustar_predecir,
    columnas_delta,
    evaluar_calibrado_v2,
    metricas_calibrado,
    preparar_datos_calibrados,
)

RAIZ = Path(__file__).resolve().parents[2]
OUT_DIR = RAIZ / "results" / "modeling" / "experimento_papagei_calibrado"
K_CALIBRACION = 3
N_BOOTSTRAP = 2000
TOLERANCIA_OFICIAL_MMHG = 0.01
COLS_FM_DELTA: tuple[str, ...] = tuple(
    f"delta_feat_fm_pc{i:02d}" for i in range(1, N_COMPONENTES + 1)
)
MODELOS: tuple[str, ...] = (
    "solo_calibracion",
    "ridge_con_pat",
    "ridge_con_pat_mas_fm",
    "lightgbm_con_pat",
    "lightgbm_con_pat_mas_fm",
)


def embeddings_de(df: pd.DataFrame, emb: pd.DataFrame) -> np.ndarray:
    claves = pd.DataFrame(
        {
            "subject_id": df["subject_id"].astype(str).to_numpy(),
            "win_index": df["win_index"].astype(np.int64).to_numpy(),
        }
    )
    unido = claves.merge(
        emb, on=["subject_id", "win_index"], how="left", validate="1:1", indicator=True
    )
    faltan = unido.loc[unido["_merge"] != "both", ["subject_id", "win_index"]]
    if len(faltan):
        raise ValueError(
            f"{len(faltan)} ventana(s) sin embedding: "
            f"{faltan.head(10).to_records(index=False).tolist()}"
        )
    return np.stack(unido["emb"].to_numpy()).astype(np.float32)


def delta_embeddings(
    df_calib: pd.DataFrame, df_obj: pd.DataFrame, emb: pd.DataFrame
) -> np.ndarray:
    E_cal = embeddings_de(df_calib, emb)
    sid_cal = df_calib["subject_id"].astype(str).to_numpy()
    base = {s: E_cal[sid_cal == s].mean(axis=0) for s in np.unique(sid_cal)}
    E_obj = embeddings_de(df_obj, emb)
    sid_obj = df_obj["subject_id"].astype(str).to_numpy()
    faltan = sorted(set(sid_obj) - set(base))
    if faltan:
        raise ValueError(f"Pacientes sin ventanas de calibración: {faltan[:10]}")
    return E_obj - np.stack([base[s] for s in sid_obj])


def preparar(
    abt: pd.DataFrame, emb: pd.DataFrame, k_calibracion: int = K_CALIBRACION,
    semilla: int = SEMILLA_DEFAULT,
) -> dict[str, Any]:
    dev = abt[abt["split"].isin(["train", "val"])]
    assert not dev["split"].eq("test").any(), "una fila de test llegó al experimento"
    df_calib, ev = preparar_datos_calibrados(dev, k_calibracion=k_calibracion)
    tr = ev[ev["split"] == "train"].reset_index(drop=True)
    va = ev[ev["split"] == "val"].reset_index(drop=True)
    D_tr = delta_embeddings(df_calib, tr, emb)
    D_va = delta_embeddings(df_calib, va, emb)
    Z_tr, Z_va = pcs_del_pliegue(D_tr, D_va, semilla)
    tr_fm, va_fm = tr.copy(), va.copy()
    for j, c in enumerate(COLS_FM_DELTA):
        tr_fm[c] = Z_tr[:, j]
        va_fm[c] = Z_va[:, j]
    return {"tr": tr, "va": va, "tr_fm": tr_fm, "va_fm": va_fm, "df_calib": df_calib,
            "D_tr": D_tr, "D_va": D_va}


def _mae_pacientes(va: pd.DataFrame, pred: np.ndarray) -> pd.Series:
    err = np.abs(np.asarray(pred, float) - va["target_real"].to_numpy(float))
    return pd.Series(err).groupby(va["subject_id"].astype(str).to_numpy()).mean()


def _tabla_paciente_calibrado(va: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    y_v = (va["target_real"].to_numpy(float) >= UMBRAL_HTA).astype(int)
    pac = pd.DataFrame(
        {"s": va["subject_id"].astype(str).to_numpy(), "y": y_v, "p": np.asarray(pred, float)}
    ).groupby("s").mean()
    return pd.DataFrame({"y": (pac["y"] >= 0.5).astype(int), "p": pac["p"]})


def ic_bootstrap_pacientes(
    va: pd.DataFrame, pred_sin: np.ndarray, pred_con: np.ndarray,
    n_boot: int = N_BOOTSTRAP, semilla: int = SEMILLA_DEFAULT,
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    m_sin, m_con = _mae_pacientes(va, pred_sin), _mae_pacientes(va, pred_con)
    dif_mae = (m_sin - m_con.loc[m_sin.index]).to_numpy(float)
    t_sin, t_con = _tabla_paciente_calibrado(va, pred_sin), _tabla_paciente_calibrado(va, pred_con)
    t_con = t_con.loc[t_sin.index]
    y, ps, pc = t_sin["y"].to_numpy(), t_sin["p"].to_numpy(), t_con["p"].to_numpy()
    rng = np.random.default_rng(semilla)
    n = len(dif_mae)
    d_mae, d_auc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d_mae.append(dif_mae[idx].mean())
        if len(np.unique(y[idx])) == 2:
            d_auc.append(roc_auc_score(y[idx], pc[idx]) - roc_auc_score(y[idx], ps[idx]))
    auc_ok = len(np.unique(y)) == 2
    return {
        "delta_mae_paciente_sin_menos_con": {
            "diferencia": float(dif_mae.mean()),
            "ic_inf": float(np.quantile(d_mae, 0.025)),
            "ic_sup": float(np.quantile(d_mae, 0.975)),
        },
        "delta_auc_paciente_con_menos_sin": {
            "diferencia": float(roc_auc_score(y, pc) - roc_auc_score(y, ps)) if auc_ok
            else float("nan"),
            "ic_inf": float(np.quantile(d_auc, 0.025)) if d_auc else float("nan"),
            "ic_sup": float(np.quantile(d_auc, 0.975)) if d_auc else float("nan"),
            "n_bootstrap_validos": len(d_auc),
        },
        "n_pacientes": int(n),
        "n_bootstrap": int(n_boot),
    }


def evaluar(
    abt: pd.DataFrame, emb: pd.DataFrame, semilla: int = SEMILLA_DEFAULT,
    verificar_oficial: bool = True,
) -> dict[str, Any]:
    d = preparar(abt, emb, K_CALIBRACION, semilla)
    tr, va, tr_fm, va_fm = d["tr"], d["va"], d["tr_fm"], d["va_fm"]
    cols = {"sin_fm": columnas_delta(tr, True), "con_fm": columnas_delta(tr_fm, True)}
    assert set(COLS_FM_DELTA) <= set(cols["con_fm"]), "columnas_delta no tomó las PCs"
    assert not set(COLS_FM_DELTA) & set(cols["sin_fm"])
    print(f"[papagei_calibrado] columnas delta sin PaPaGei: {len(cols['sin_fm'])} · "
          f"con PaPaGei: {len(cols['con_fm'])}", flush=True)

    base = va["target_base"].to_numpy(float)
    preds = {
        "solo_calibracion": base.copy(),
        "ridge_con_pat": base + _ajustar_predecir("ridge", tr, va, cols["sin_fm"], semilla),
        "ridge_con_pat_mas_fm": base
        + _ajustar_predecir("ridge", tr_fm, va_fm, cols["con_fm"], semilla),
        "lightgbm_con_pat": base
        + _ajustar_predecir("lightgbm", tr, va, cols["sin_fm"], semilla),
        "lightgbm_con_pat_mas_fm": base
        + _ajustar_predecir("lightgbm", tr_fm, va_fm, cols["con_fm"], semilla),
    }
    metricas = {m: metricas_calibrado(va, preds[m]) for m in MODELOS}

    verificacion: dict[str, Any] = {"realizada": False}
    if verificar_oficial:
        oficial = evaluar_calibrado_v2(abt, k_calibracion=K_CALIBRACION, semilla=semilla)
        mae_of = oficial["modelos"]["lightgbm_calibrado_con_pat"]["mae"]
        dif = abs(metricas["lightgbm_con_pat"]["mae"] - mae_of)
        verificacion = {"realizada": True, "mae_oficial": mae_of,
                        "mae_experimento": metricas["lightgbm_con_pat"]["mae"],
                        "diferencia_mmhg": dif}
        if dif > TOLERANCIA_OFICIAL_MMHG:
            raise RuntimeError(
                f"lightgbm_con_pat no reproduce el modo calibrado oficial: MAE "
                f"{metricas['lightgbm_con_pat']['mae']:.4f} vs {mae_of:.4f} mmHg "
                f"(diferencia {dif:.4f} > {TOLERANCIA_OFICIAL_MMHG})."
            )

    ics = {
        "ridge": ic_bootstrap_pacientes(va, preds["ridge_con_pat"],
                                        preds["ridge_con_pat_mas_fm"], semilla=semilla),
        "lightgbm": ic_bootstrap_pacientes(va, preds["lightgbm_con_pat"],
                                           preds["lightgbm_con_pat_mas_fm"], semilla=semilla),
    }
    real = va["target_real"].to_numpy(float)
    dist = va["distancia_calibracion"].to_numpy()
    por_distancia = [
        {"distancia": int(k), "n_ventanas": int((dist == k).sum()),
         **{f"mae_{m}": float(np.abs(preds[m] - real)[dist == k].mean()) for m in MODELOS}}
        for k in np.unique(dist)
    ]
    mejora = bool(
        ics["lightgbm"]["delta_mae_paciente_sin_menos_con"]["ic_inf"] > 0
        or ics["ridge"]["delta_mae_paciente_sin_menos_con"]["ic_inf"] > 0
    )
    pred_df = va[["subject_id", "win_index", "split", "distancia_calibracion",
                  "target_base", "target_real"]].copy()
    for m in MODELOS:
        pred_df[f"pred_{m}"] = preds[m]
    return {
        "k_calibracion": K_CALIBRACION,
        "semilla": semilla,
        "n_pacientes_train": int(tr["subject_id"].nunique()),
        "n_pacientes_val": int(va["subject_id"].nunique()),
        "n_ventanas_val": int(len(va)),
        "n_columnas_delta": {k: len(v) for k, v in cols.items()},
        "n_componentes_pca": N_COMPONENTES,
        "verificacion_vs_oficial": verificacion,
        "metricas": metricas,
        "ic_bootstrap_pacientes": ics,
        "error_por_distancia": por_distancia,
        "papagei_mejora_calibrado": mejora,
        "criterio": "ic_inf de ΔMAE paciente (sin − con PaPaGei) > 0 en LightGBM o en Ridge",
        "limitacion": LIMITACION,
        "predicciones_val": pred_df,
    }


def _f(v: Any, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}"


def resumen_md(r: dict[str, Any]) -> str:
    lineas = [
        "# Experimento PaPaGei-S en el modo calibrado (val)",
        "",
        f"k = {r['k_calibracion']} · {r['n_pacientes_val']} pacientes y {r['n_ventanas_val']} "
        f"ventanas de val · columnas delta sin / con PaPaGei: "
        f"{r['n_columnas_delta']['sin_fm']} / {r['n_columnas_delta']['con_fm']}.",
        "",
        "| Modelo | MAE | ME ± DE | AAMI | AUC ventana | AUC paciente |",
        "|---|---|---|---|---|---|",
    ]
    for m in MODELOS:
        x = r["metricas"][m]
        lineas.append(
            f"| {m} | {_f(x['mae'])} | {_f(x['me'])} ± {_f(x['sd'])} | "
            f"{'sí' if x['aami_cumple'] else 'no'} | {_f(x['auc_ventana'], 3)} | "
            f"{_f(x['auc_paciente'], 3)} |"
        )
    lineas += ["", "## IC 95 % bootstrap por paciente", ""]
    for tipo, ic in r["ic_bootstrap_pacientes"].items():
        a, b = ic["delta_mae_paciente_sin_menos_con"], ic["delta_auc_paciente_con_menos_sin"]
        lineas.append(
            f"* {tipo}: ΔMAE paciente (sin − con) {_f(a['diferencia'])} "
            f"[{_f(a['ic_inf'])}; {_f(a['ic_sup'])}] mmHg · ΔAUC paciente (con − sin) "
            f"{_f(b['diferencia'], 3)} [{_f(b['ic_inf'], 3)}; {_f(b['ic_sup'], 3)}]"
        )
    v = r["verificacion_vs_oficial"]
    if v.get("realizada"):
        lineas += ["", f"Verificación: lightgbm_con_pat {_f(v['mae_experimento'], 4)} vs oficial "
                       f"{_f(v['mae_oficial'], 4)} mmHg (diferencia {_f(v['diferencia_mmhg'], 4)})."]
    lineas += [
        "",
        f"**papagei_mejora_calibrado = {r['papagei_mejora_calibrado']}** ({r['criterio']}).",
        "",
        f"Limitación: {r['limitacion']}.",
    ]
    return "\n".join(lineas) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PaPaGei-S en el modo calibrado (experimento).")
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)

    from src.modeling.abt import cargar_abt

    abt = cargar_abt(ConfigFase3().abt_dir)
    res = evaluar(abt, cargar_embeddings(), semilla=args.semilla)
    pred = res.pop("predicciones_val")
    args.out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.out / "predicciones_val.csv", index=False)
    (args.out / "resumen.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    (args.out / "resumen.md").write_text(resumen_md(res), encoding="utf-8")
    print(resumen_md(res))
    print(f"[papagei_calibrado] resultados en {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
