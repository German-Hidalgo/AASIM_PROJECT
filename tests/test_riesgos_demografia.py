from __future__ import annotations

import numpy as np
import pandas as pd
import synthetic_pulsedb as sp
from synthetic_fase4 import config_tmp

from src.evaluation.riesgos import perturbar_senales
from src.modeling.escalera_modelos import ajustar_escalon
from src.serving.inferencia import features_de_ventana

FS = 125.0


def _ventanas(seed: int, n: int, pat: float) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [
        sp.ventana_sintetica(rng, pat + rng.normal(0, 8), 72.0, seed=seed * 100 + j,
                             retardo_equipo_ms=450.0)
        for j in range(n)
    ]


def test_perturbar_senales_con_modelo_que_usa_demografia(tmp_path) -> None:
    cfg = config_tmp(tmp_path)
    filas = []
    for k in range(6):
        edad, sexo = 40.0 + 5 * k, "M" if k % 2 else "F"
        pat = 200.0 + 15 * k
        for v in _ventanas(k + 1, 4, pat):
            f = features_de_ventana(v["ecg"], v["ppg"], FS, edad=edad, sexo=sexo)
            f.update({"subject_id": f"SUBJ-{k:05d}", "sbp_mmhg": sp.pas_desde_pat(pat)})
            filas.append(f)
    modelo = ajustar_escalon("3_ridge_nucleo", pd.DataFrame(filas), semilla=1, verbose=False)
    assert {"feat_demo_edad", "feat_demo_sexo_m"} <= set(modelo.columnas)

    val_ids = ["SUBJ-00100", "SUBJ-00101", "SUBJ-00999"]
    for i, sid in enumerate(val_ids):
        vs = _ventanas(50 + i, 3, 250.0)
        carpeta = cfg.splits_dir / "val" / sid
        carpeta.mkdir(parents=True)
        np.savez(
            carpeta / "senales.npz",
            ecg=np.stack([v["ecg"] for v in vs]),
            ppg=np.stack([v["ppg"] for v in vs]),
            sbp_mmhg=np.full(len(vs), sp.pas_desde_pat(250.0)),
            quality_flag=np.zeros(len(vs), dtype=np.int64),
        )
    abt = pd.DataFrame(
        {
            "subject_id": ["SUBJ-00100", "SUBJ-00100", "SUBJ-00101"],
            "age": [61.0, 61.0, 47.0],
            "biological_sex": ["F", "F", "M"],
        }
    )

    out = perturbar_senales(cfg, modelo, val_ids, semilla=3, abt=abt)
    assert isinstance(out, dict)
    assert out["limpia"]["n"] > 0
    assert out["limpia"]["n"] == 6
    assert out["sin_demografia"] == 1


def test_evaluar_pasa_edad_y_sexo(tmp_path, monkeypatch) -> None:
    import src.serving.inferencia as inf

    cfg = config_tmp(tmp_path)
    vs = _ventanas(7, 2, 250.0)
    carpeta = cfg.splits_dir / "val" / "SUBJ-00200"
    carpeta.mkdir(parents=True)
    np.savez(
        carpeta / "senales.npz",
        ecg=np.stack([v["ecg"] for v in vs]),
        ppg=np.stack([v["ppg"] for v in vs]),
        sbp_mmhg=np.full(2, 130.0),
        quality_flag=np.zeros(2, dtype=np.int64),
    )
    vistos: list[tuple] = []

    def falsa(ecg, ppg, fs=125.0, edad=None, sexo=None):
        vistos.append((edad, sexo))
        return {"quality_flag": 1}

    monkeypatch.setattr(inf, "features_de_ventana", falsa)
    abt = pd.DataFrame({"subject_id": ["SUBJ-00200"], "age": [70.0], "biological_sex": ["M"]})
    perturbar_senales(cfg, modelo=None, val_ids=["SUBJ-00200"], semilla=0, abt=abt)
    assert vistos and set(vistos) == {(70.0, "M")}
