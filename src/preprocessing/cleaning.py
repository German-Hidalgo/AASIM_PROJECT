from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

EDAD_RANGO: tuple[float, float] = (18.0, 120.0)
BMI_RANGO: tuple[float, float] = (10.0, 80.0)
ALTURA_CM_RANGO: tuple[float, float] = (100.0, 250.0)
PESO_KG_RANGO: tuple[float, float] = (30.0, 300.0)


@dataclass
class CleaningReport:
    n_filas: int = 0
    n_imputadas: int = 0
    n_atipicos: int = 0
    n_corregidas: int = 0
    n_duplicados: int = 0
    imputadas: dict[str, int] = field(default_factory=dict)
    atipicos: dict[str, int] = field(default_factory=dict)

    def merge(self, other: CleaningReport) -> CleaningReport:
        raise NotImplementedError("Pendiente: fusionar contadores de limpieza")


def imputar_faltantes(
    datos: pd.DataFrame,
    columnas: tuple[str, ...] = ("Subj_BMI", "Subj_Height", "Subj_Weight"),
) -> tuple[pd.DataFrame, CleaningReport]:
    raise NotImplementedError("Pendiente: imputación de faltantes + indicadores")


def marcar_atipicos(
    datos: pd.DataFrame,
    rangos: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    raise NotImplementedError("Pendiente: marcado de atípicos por rangos")


def corregir_etiquetas_presion(
    sbp: np.ndarray,
    dbp: np.ndarray,
    limits: object | None = None,
) -> tuple[np.ndarray, CleaningReport]:
    raise NotImplementedError("Pendiente: reubicar/envolver el censurado de etiquetas")


def detectar_duplicados(
    datos: pd.DataFrame,
    claves: tuple[str, ...] = ("subject_id",),
) -> tuple[pd.DataFrame, CleaningReport]:
    raise NotImplementedError("Pendiente: detección de duplicados por clave")


def limpiar_catalogo_sujetos(
    sujetos: pd.DataFrame,
) -> tuple[pd.DataFrame, CleaningReport]:
    raise NotImplementedError("Pendiente: orquestar la limpieza del catálogo")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--catalogo", type=Path, default=Path("data/processed/pulsedb_catalogo")
    )
    p.add_argument("--out", type=Path, default=Path("data/processed/pulsedb_limpio"))
    args = p.parse_args(argv)  # noqa: F841

    raise NotImplementedError("Pendiente: cablear el CLI de limpieza")


if __name__ == "__main__":
    sys.exit(main())
