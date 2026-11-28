from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py  # noqa: F401
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

FS_PULSEDB: float = 125.0
FUENTES: tuple[str, ...] = ("PulseDB_MIMIC", "PulseDB_Vital")
CAMPOS_ETIQUETA: tuple[str, ...] = ("IncludeFlag", "SegSBP", "SegDBP", "ABP_Lag")


@dataclass(frozen=True)
class VentanaInspeccion:
    ecg: FloatArray
    abp: FloatArray
    sbp: float
    dbp: float
    include_flag: float
    abp_lag_samples: float
    fs: float = FS_PULSEDB

    @property
    def t_ecg_s(self) -> FloatArray:
        return np.arange(self.ecg.size, dtype=np.float64) / self.fs

    @property
    def t_abp_s(self) -> FloatArray:
        return np.arange(self.abp.size, dtype=np.float64) / self.fs


def localizar_archivos(
    raiz: Path,
    fuentes: Sequence[str] = FUENTES,
) -> list[Path]:
    raise NotImplementedError("Pendiente: localizar los .mat de Segment_Files")


def es_hdf5_v73(mat_path: Path) -> bool:
    raise NotImplementedError("Pendiente: verificar formato HDF5 con h5py.is_hdf5")


def inspeccionar_estructura(mat_path: Path) -> dict[str, Any]:
    raise NotImplementedError("Pendiente: recorrer #refs# y Subj_Wins")


def leer_ventana(
    mat_path: Path, ventana: int = 0, fs: float = FS_PULSEDB
) -> VentanaInspeccion:
    raise NotImplementedError("Pendiente: dereferenciar ECG_Raw/ABP_Raw y etiquetas")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--raiz",
        type=Path,
        default=Path("data/raw/datos_drive/PulseDB_v2_0"),
        help="Raíz de PulseDB v2.0 (contiene Segment_Files).",
    )
    p.add_argument(
        "--archivo",
        type=Path,
        default=None,
        help="Un .mat concreto; si se omite se usa el primero encontrado.",
    )
    p.add_argument(
        "--ventana", type=int, default=0, help="Índice de ventana a inspeccionar."
    )
    p.add_argument(
        "--estructura",
        action="store_true",
        help="Describe la estructura del .mat en lugar de leer una ventana.",
    )
    args = p.parse_args(argv)  # noqa: F841

    raise NotImplementedError("Pendiente: cablear el CLI de inspección")


if __name__ == "__main__":
    sys.exit(main())
