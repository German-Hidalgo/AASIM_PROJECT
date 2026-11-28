from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.config import _ROOT, SEMILLA_DEFAULT, ConfigFase3

OUT4 = _ROOT / "results" / "evaluation" / "fase4"

DECLARACION_REGULATORIA = (
    "Prueba de concepto académica. No apto para diagnóstico clínico."
)


@dataclass(frozen=True)
class ConfigFase4:
    semilla: int = SEMILLA_DEFAULT
    fase3: ConfigFase3 = field(default_factory=ConfigFase3)
    fase3_v2_dir: Path = _ROOT / "results" / "modeling" / "fase3_v2"
    out_dir: Path = OUT4
    figura_dir: Path = OUT4 / "figuras"
    tabla_dir: Path = OUT4 / "tablas"
    modelos_dir: Path = _ROOT / "build" / "modelos" / "aasim_pas"
    costos: Path = _ROOT / "config" / "costos_fase4.json"
    splits_dir: Path = _ROOT / "data" / "splits"
    n_bootstrap: int = 1000
    alfa: float = 0.10
    alfa_ic: float = 0.05
    umbrales_hta: tuple[float, ...] = (140.0, 130.0)
    min_pacientes_subgrupo: int = 20
    min_celda_publicable: int = 5
    error_critico_mmhg: float = 15.0

    @property
    def oof(self) -> Path:
        return self.fase3_v2_dir / "predicciones_oof.csv"

    @property
    def test(self) -> Path:
        return self.fase3.out_base / "predicciones_test.csv"

    @property
    def escalera(self) -> Path:
        return self.fase3_v2_dir / "escalera_modelos.json"

    @property
    def test_final(self) -> Path:
        return self.fase3.out_base / "test_final.json"

    @property
    def modelo_final(self) -> Path:
        return self.fase3.out_base / "modelo_final"

    @property
    def calibrado(self) -> Path:
        return self.fase3_v2_dir / "calibrado" / "resumen_calibrado.json"

    def preparar(self) -> None:
        for d in (self.out_dir, self.figura_dir, self.tabla_dir):
            d.mkdir(parents=True, exist_ok=True)


class EntradaFaltanteError(FileNotFoundError):
    pass


def leer_escalera(cfg: ConfigFase4) -> dict[str, Any]:
    if not cfg.escalera.exists():
        return {}
    return json.loads(cfg.escalera.read_text(encoding="utf-8"))


ORIGEN_ESCALERA = "escalera"
ORIGEN_POR_DEFECTO = "por_defecto_ninguno_cumplio"


def escalon_seleccionado(
    cfg: ConfigFase4, oof: pd.DataFrame | None = None, con_origen: bool = False
) -> str | tuple[str, str]:
    esc = leer_escalera(cfg)
    elegido = esc.get("modelo_seleccionado")
    if elegido:
        return (str(elegido), ORIGEN_ESCALERA) if con_origen else str(elegido)
    filas = [r for r in esc.get("escalera", []) if r.get("id") != "1_dummy"]
    if filas:
        e = str(min(filas, key=lambda r: r.get("mae_val_paciente", math.inf))["id"])
    elif oof is not None and not oof.empty:
        no_dummy = [x for x in oof["escalon"].unique() if x != "1_dummy"]
        e = str((no_dummy or list(oof["escalon"].unique()))[0])
    else:
        raise EntradaFaltanteError("No hay escalón seleccionado ni predicciones OOF.")
    print(
        f"AVISO: la escalera no eligió modelo; se analiza {e} por menor MAE (NO aprobado).",
        flush=True,
    )
    return (e, ORIGEN_POR_DEFECTO) if con_origen else e


def cargar_oof(cfg: ConfigFase4, escalon: str | None = None) -> pd.DataFrame:
    if not cfg.oof.exists():
        raise EntradaFaltanteError(
            f"No existe {cfg.oof}: corra antes --fase 3 --pasos escalera"
        )
    df = pd.read_csv(cfg.oof)
    df["subject_id"] = df["subject_id"].astype(str)
    if escalon is not None:
        df = df[df["escalon"] == escalon].reset_index(drop=True)
    return df


def cargar_test(cfg: ConfigFase4) -> pd.DataFrame | None:
    if not cfg.test.exists():
        return None
    df = pd.read_csv(cfg.test)
    df["subject_id"] = df["subject_id"].astype(str)
    return df


def cargar_dummy_oof(cfg: ConfigFase4) -> pd.DataFrame | None:
    try:
        d = cargar_oof(cfg, "1_dummy")
    except EntradaFaltanteError:
        return None
    return d if not d.empty else None


def cargar_json(ruta: Path) -> dict[str, Any] | None:
    if not Path(ruta).exists():
        return None
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def a_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): a_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [a_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [a_json(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.DataFrame):
        return a_json(obj.to_dict(orient="records"))
    if isinstance(obj, pd.Series):
        return a_json(obj.to_dict())
    return obj


def guardar_json(ruta: Path, datos: dict[str, Any]) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    datos = {"declaracion_regulatoria": DECLARACION_REGULATORIA, **datos}
    ruta.write_text(
        json.dumps(a_json(datos), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return ruta


def plt_sin_pantalla():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def guardar_figura(fig, ruta: Path) -> Path:
    plt = plt_sin_pantalla()
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.01, 0.005, DECLARACION_REGULATORIA, fontsize=6, color="gray")
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ruta


def cargar_abt_fase4(cfg: ConfigFase4) -> pd.DataFrame:
    from src.modeling.abt import cargar_abt

    abt = cargar_abt(cfg.fase3.abt_dir)
    abt["subject_id"] = abt["subject_id"].astype(str)
    return abt


def semilla_escalera(cfg: ConfigFase4) -> int:
    return int(leer_escalera(cfg).get("semilla", cfg.semilla))


def unir_con_abt(pred: pd.DataFrame, abt: pd.DataFrame) -> pd.DataFrame:
    extra = [
        c
        for c in abt.columns
        if c.startswith("feat_") or c in ("quality_flag", "bsqi", "ksqi", "psqi", "ssqi", "sqi_composite")
    ]
    claves = ["subject_id", "win_index"]
    der = abt[claves + extra].drop_duplicates(subset=claves)
    return pred.merge(der, on=claves, how="left")


def modelos_por_pliegue(
    dev: pd.DataFrame,
    oof_sel: pd.DataFrame,
    escalon: str,
    target: str,
    semilla: int,
) -> list[tuple[int, Any, pd.DataFrame]]:
    from src.modeling.escalera_modelos import ajustar_escalon

    out = []
    for k in sorted(oof_sel["pliegue"].dropna().unique()):
        val_s = set(oof_sel.loc[oof_sel["pliegue"] == k, "subject_id"].astype(str))
        es_val = dev["subject_id"].astype(str).isin(val_s)
        modelo = ajustar_escalon(
            escalon, dev.loc[~es_val], target=target, semilla=semilla + int(k), verbose=False
        )
        out.append((int(k), modelo, dev.loc[es_val].reset_index(drop=True)))
    return out
