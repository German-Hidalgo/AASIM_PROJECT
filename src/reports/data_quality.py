from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np  # noqa: F401
import pandas as pd

UMBRAL_ELIMINAR_PCT: float = 60.0
UMBRAL_IMPUTAR_PCT: float = 30.0


def tabla_faltantes(
    df: pd.DataFrame,
    umbral_eliminar: float = UMBRAL_ELIMINAR_PCT,
    umbral_imputar: float = UMBRAL_IMPUTAR_PCT,
) -> pd.DataFrame:
    raise NotImplementedError("Pendiente: porcentaje de faltantes y acción")


def tabla_cardinalidad(df: pd.DataFrame) -> pd.DataFrame:
    raise NotImplementedError("Pendiente: cardinalidad por columna")


def outlier_bounds_iqr(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    raise NotImplementedError("Pendiente: límites IQR de Tukey")


def outlier_summary(
    df_num: pd.DataFrame,
    method: str = "iqr",
    k: float = 1.5,
    z: float = 3.0,
) -> pd.DataFrame:
    raise NotImplementedError("Pendiente: resumen de atípicos IQR/z")


def banderas_plausibilidad(
    df: pd.DataFrame,
    reglas: Mapping[str, tuple[float, float]],
) -> pd.DataFrame:
    raise NotImplementedError("Pendiente: banderas de plausibilidad por reglas")


def matriz_correlacion(df_num: pd.DataFrame) -> pd.DataFrame:
    raise NotImplementedError("Pendiente: matriz de correlación")


def tabla_balance_clases(series: pd.Series) -> pd.DataFrame:
    raise NotImplementedError("Pendiente: balance de clases")


def plan_calidad_datos(problemas: Sequence[Mapping[str, str]]) -> pd.DataFrame:
    raise NotImplementedError("Pendiente: plantilla del plan de calidad")


def recomendaciones_modelado(
    tarea: str,
    target: str,
    *,
    asimetria: float | None = None,
    desbalance: float | None = None,
) -> list[str]:
    raise NotImplementedError("Pendiente: recomendaciones de modelado")


def plot_faltantes_y_cardinalidad(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    raise NotImplementedError("Pendiente: gráficos de faltantes y cardinalidad")


def plot_outliers_boxplots(df_num: pd.DataFrame, out_dir: Path) -> list[Path]:
    raise NotImplementedError("Pendiente: boxplots univariados")


def plot_matriz_correlacion(corr: pd.DataFrame, out_dir: Path) -> list[Path]:
    raise NotImplementedError("Pendiente: mapa de calor de correlación")


def plot_balance_clases(series: pd.Series, out_dir: Path) -> list[Path]:
    raise NotImplementedError("Pendiente: barras de balance de clases")


def informe_calidad_datos(
    df: pd.DataFrame,
    target: str | None = None,
    reglas: Mapping[str, tuple[float, float]] | None = None,
    out_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    raise NotImplementedError("Pendiente: orquestar el informe de calidad")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True, help="CSV del conjunto de datos.")
    p.add_argument("--target", type=str, default=None, help="Variable objetivo.")
    p.add_argument("--out", type=Path, default=None, help="Directorio de figuras.")
    args = p.parse_args(argv)  # noqa: F841

    raise NotImplementedError("Pendiente: cablear el CLI del informe de calidad")


if __name__ == "__main__":
    sys.exit(main())
