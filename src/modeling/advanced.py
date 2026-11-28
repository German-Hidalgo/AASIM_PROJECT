from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modeling.baselines import SEMILLA_DEFAULT, ResultadoModelo
from src.modeling.config import ConfigFase3


@dataclass
class MlpTorch:
    capas: tuple[int, ...] = (64, 32)
    epocas: int = 60
    lote: int = 32
    lr: float = 1e-3
    peso_decay: float = 1e-4
    semilla: int = SEMILLA_DEFAULT
    paciencia: int | None = None
    escalar_objetivo: bool = True
    verbose_cada: int = 0

    def _dispositivo(self) -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover  # noqa: BLE001
            return "cpu"

    def __post_init__(self) -> None:
        self._dev = self._dispositivo()
        self._cls = None
        self.historial_: list[dict[str, float]] = []
        self.mejor_epoca_: int | None = None

    def _red(self, n_entrada: int, n_salida: int):
        from torch import nn

        dims = [n_entrada, *self.capas, n_salida]
        mods: list[nn.Module] = []
        for i in range(len(dims) - 2):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            mods.append(nn.ReLU())
        mods.append(nn.Linear(dims[-2], dims[-1]))
        return nn.Sequential(*mods)

    def _codificar(self, y_vals: np.ndarray) -> np.ndarray:
        if self._probs_:
            return np.searchsorted(self._cls, y_vals).astype(np.int64)
        y = y_vals.astype(np.float32).reshape(-1, 1)
        return ((y - self._y_media) / self._y_de).astype(np.float32)

    def fit(
        self,
        X: np.ndarray,
        y: Any,
        X_val: np.ndarray | None = None,
        y_val: Any = None,
    ) -> MlpTorch:
        import copy

        import torch
        from torch import nn

        X = np.asarray(X, dtype=np.float32)
        y_vals = y.to_numpy() if isinstance(y, pd.Series) else np.asarray(y)
        self._probs_ = y_vals.dtype.kind not in "iuf"
        if self._probs_:
            self._cls = np.unique(y_vals)
            n_salida = len(self._cls)
            perdida = nn.CrossEntropyLoss()
        else:
            n_salida = 1
            perdida = nn.MSELoss()
            yf = y_vals.astype(np.float64)
            self._y_media = float(yf.mean()) if self.escalar_objetivo else 0.0
            de = float(yf.std()) if self.escalar_objetivo else 1.0
            self._y_de = de if de > 0 else 1.0

        torch.manual_seed(self.semilla)
        red = self._red(int(X.shape[1]), n_salida).to(self._dev)
        opt = torch.optim.Adam(
            red.parameters(), lr=self.lr, weight_decay=self.peso_decay
        )
        Xt = torch.tensor(X, device=self._dev)
        yt = torch.tensor(self._codificar(y_vals), device=self._dev)
        hay_val = X_val is not None and y_val is not None
        if hay_val:
            yv_vals = (
                y_val.to_numpy() if isinstance(y_val, pd.Series) else np.asarray(y_val)
            )
            Xv = torch.tensor(np.asarray(X_val, dtype=np.float32), device=self._dev)
            yv = torch.tensor(self._codificar(yv_vals), device=self._dev)

        self.historial_ = []
        mejor_val, mejor_estado, sin_mejora = float("inf"), None, 0
        n = len(Xt)
        for epoca in range(1, self.epocas + 1):
            red.train()
            perm = torch.randperm(n, device=self._dev)
            suma = 0.0
            for i in range(0, n, self.lote):
                idx = perm[i : i + self.lote]
                opt.zero_grad()
                loss = perdida(red(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                suma += float(loss.item()) * len(idx)
            red.eval()
            fila: dict[str, float] = {"epoca": epoca, "perdida_train": suma / n}
            with torch.no_grad():
                if not self._probs_:
                    out_tr = red(Xt)
                    fila["mae_train"] = float(
                        (out_tr - yt).abs().mean().item() * self._y_de
                    )
                if hay_val:
                    out_v = red(Xv)
                    fila["perdida_val"] = float(perdida(out_v, yv).item())
                    if not self._probs_:
                        fila["mae_val"] = float(
                            (out_v - yv).abs().mean().item() * self._y_de
                        )
            self.historial_.append(fila)
            if self.verbose_cada and (
                epoca == 1 or epoca % self.verbose_cada == 0 or epoca == self.epocas
            ):
                print("    " + _formatear_epoca(fila, self.epocas), flush=True)
            if hay_val and self.paciencia is not None:
                if fila["perdida_val"] < mejor_val - 1e-6:
                    mejor_val, sin_mejora = fila["perdida_val"], 0
                    mejor_estado = copy.deepcopy(red.state_dict())
                    self.mejor_epoca_ = epoca
                else:
                    sin_mejora += 1
                    if sin_mejora >= self.paciencia:
                        if self.verbose_cada:
                            print(
                                f"    parada temprana en la época {epoca} "
                                f"(mejor: {self.mejor_epoca_})",
                                flush=True,
                            )
                        break
        if mejor_estado is not None:
            red.load_state_dict(mejor_estado)
        self._red_ = red
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        red = self._red_.to(self._dev).eval()
        Xt = torch.tensor(np.asarray(X, dtype=np.float32), device=self._dev)
        with torch.no_grad():
            out = red(Xt).cpu().numpy()
        if self._probs_:
            return self._cls[np.argmax(out, axis=1)]
        return out.ravel() * self._y_de + self._y_media


def _formatear_epoca(fila: dict[str, float], total: int) -> str:
    partes = [f"época {int(fila['epoca']):4d}/{total}"]
    if "mae_train" in fila:
        partes.append(f"MAE train {fila['mae_train']:6.2f}")
    if "mae_val" in fila:
        partes.append(f"MAE val {fila['mae_val']:6.2f} mmHg")
    partes.append(f"pérdida train {fila['perdida_train']:.4f}")
    if "perdida_val" in fila:
        partes.append(f"val {fila['perdida_val']:.4f}")
    return " · ".join(partes)


def modelos_avanzados(
    tarea: str, usar_mlp: bool = True, semilla: int = SEMILLA_DEFAULT
) -> dict[str, Any]:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        _LGB = True
    except ImportError:  # pragma: no cover
        _LGB = False

    def _rf() -> Any:
        if tarea == "regresion":
            return RandomForestRegressor(
                n_estimators=200, random_state=semilla, n_jobs=-1
            )
        return RandomForestClassifier(n_estimators=200, random_state=semilla, n_jobs=-1)

    modelos: dict[str, Any] = {"RandomForest": _rf}

    if _LGB:

        def _lgb() -> Any:
            if tarea == "regresion":
                return LGBMRegressor(
                    n_estimators=200, random_state=semilla, n_jobs=-1, verbosity=-1
                )
            return LGBMClassifier(
                n_estimators=200, random_state=semilla, n_jobs=-1, verbosity=-1
            )

        modelos["LightGBM"] = _lgb

    if usar_mlp:

        def _mlp() -> MlpTorch:
            return MlpTorch(semilla=semilla)

        modelos["MLP_torch"] = _mlp
    return modelos


def entrenar_avanzados(
    abt: pd.DataFrame,
    target: str,
    tarea: str,
    semilla: int = SEMILLA_DEFAULT,
    usar_mlp: bool = True,
) -> list[ResultadoModelo]:
    from src.modeling.validation import (
        validacion_agrupada,
    )

    modelos = modelos_avanzados(tarea, usar_mlp=usar_mlp, semilla=semilla)
    resultados: list[ResultadoModelo] = []

    from src.modeling.baselines import preparar_target

    abt_uso, target_uso = preparar_target(abt, target, tarea)
    principal = "mae" if tarea == "regresion" else "macro_f1"

    for nombre, fabrica in modelos.items():
        try:
            tabla = validacion_agrupada(
                abt_uso,
                target_uso,
                tarea,
                n_splits=5,
                semilla=semilla,
                modelo=fabrica,
            )
        except Exception as exc:  # pragma: no cover  # noqa: BLE001
            print(f"[advanced] {nombre} falló: {exc}")
            continue
        if tabla.empty:
            continue
        promedio = (
            tabla[principal].mean() if principal in tabla.columns else float("nan")
        )
        metricas = {
            k: (float(tabla[k].mean()) if k in tabla.columns else float("nan"))
            for k in (
                ("mae", "rmse", "me", "sd_error", "r_pearson", "bhs_5", "aami_strato14")
                if tarea == "regresion"
                else ("balanced_accuracy", "macro_f1")
            )
        }
        n_val_total = int(sum(tabla["n_val"])) if "n_val" in tabla.columns else len(abt[abt["split"] == "train"])
        n_train_media = int(tabla["n_train"].mean()) if "n_train" in tabla.columns else len(abt[abt["split"] == "train"])
        resultados.append(
            ResultadoModelo(
                nombre=nombre,
                tarea=tarea,
                metrica_principal=principal,
                valor=float(promedio),
                metricas=metricas,
                n_train=n_train_media,
                n_val=n_val_total,
                params={"n_splits": 5, "semilla": semilla},
                semilla=semilla,
            )
        )
    return resultados


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FASE 3 - Bloque 7a: modelos avanzados")
    p.add_argument("--abt-dir", type=Path, default=None)
    p.add_argument("--target", type=str, default="sbp_mmhg")
    p.add_argument(
        "--tarea", choices=("regresion", "clasificacion"), default="regresion"
    )
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument("--no-mlp", action="store_true", help="Desactiva el MLP (torch)")
    args = p.parse_args(argv)

    import os

    from src.modeling.data_access import cargar_datos

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    cfg = ConfigFase3(abt_dir=args.abt_dir or ConfigFase3().abt_dir)
    cfg.preparar_salidas()
    abt = cargar_datos(cfg)

    resultados = entrenar_avanzados(
        abt, args.target, args.tarea, semilla=args.semilla, usar_mlp=not args.no_mlp
    )
    filas = [
        {
            "nombre": r.nombre,
            "tarea": r.tarea,
            "metrica_principal": r.metrica_principal,
            "valor": r.valor,
            **r.metricas,
            "semilla": r.semilla,
        }
        for r in resultados
    ]
    df = pd.DataFrame(filas)
    print(df.to_string(index=False))
    salida = cfg.out_base / "avanzados.csv"
    df.to_csv(salida, index=False)
    print(f"[advanced] guardado en {salida}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
