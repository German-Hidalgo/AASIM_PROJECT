from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.serving.esquemas import (
    CATEGORIAS_PAS,
    esquema_estricto,
    esquema_rango,
    fila_a_json,
    valores_no_finitos,
)

DECLARACION = "Prueba de concepto académica. No apto para diagnóstico clínico."


class IntegridadError(RuntimeError):
    pass


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _anadir_demografia(fila: dict[str, Any], edad: float | None, sexo: str | None) -> None:
    if edad is not None and np.isfinite(float(edad)):
        fila["feat_demo_edad"] = float(edad)
    if sexo in ("M", "F"):
        fila["feat_demo_sexo_m"] = 1.0 if sexo == "M" else 0.0


def features_de_ventana(
    ecg: np.ndarray,
    ppg: np.ndarray | None,
    fs: float = 125.0,
    edad: float | None = None,
    sexo: str | None = None,
) -> dict[str, Any]:
    from src.features.extract_features import process_window
    from src.features.signal_features import extraer_ecg_ppg, nombres_senal
    from src.preprocessing.filters import FilterConfig, apply_filter_chain
    from src.sqi.quality_assessment import pan_tompkins_detector

    ecg = np.asarray(ecg, dtype=np.float64).ravel()
    fila: dict[str, Any] = {n: float("nan") for n in nombres_senal()}
    if ecg.size == 0 or not np.all(np.isfinite(ecg)):
        fila.update({"quality_flag": 1, "failed_criteria": "no_finito"})
        _anadir_demografia(fila, edad, sexo)
        return fila
    ppg_arr = None if ppg is None else np.asarray(ppg, dtype=np.float64).ravel()
    ppg_ok = bool(
        ppg_arr is not None and ppg_arr.size == ecg.size and np.all(np.isfinite(ppg_arr))
    )
    cfg = FilterConfig(fs)
    filt = apply_filter_chain(ecg, cfg)
    res = process_window(ecg, fs, cfg)
    q = res.quality
    pt = pan_tompkins_detector(filt.signal, fs)
    fila.update(
        {
            "bsqi": q.bsqi,
            "ksqi": q.ksqi,
            "psqi": q.psqi,
            "ssqi": q.ssqi,
            "sqi_composite": q.sqi_composite,
            "quality_flag": q.quality_flag,
            "failed_criteria": "|".join(q.failed_criteria),
        }
    )
    if res.features is not None:
        fila.update(res.features.features)
    basicas, _ = extraer_ecg_ppg(filt.signal, ppg_arr if ppg_ok else None, fs, pt)
    fila.update(basicas)
    _anadir_demografia(fila, edad, sexo)
    return fila


class ModeloAASIM:
    def __init__(
        self,
        artefacto: dict[str, Any],
        esquema_entrada: dict[str, Any],
        esquema_salida: dict[str, Any],
        parametros: dict[str, Any],
        manifiesto: dict[str, Any],
        restricciones: list[dict[str, Any]] | None = None,
    ) -> None:
        from jsonschema import Draft202012Validator

        self.restricciones: list[dict[str, Any]] = list(restricciones or [])
        self.artefacto = artefacto
        self.columnas: list[str] = list(artefacto["columnas"])
        self.esquema_entrada = esquema_entrada
        self.esquema_salida = esquema_salida
        self.parametros = parametros
        self.manifiesto = manifiesto
        self._val_estricto = Draft202012Validator(esquema_estricto(esquema_entrada))
        self._val_rango = Draft202012Validator(esquema_rango(esquema_entrada))
        self._val_salida = Draft202012Validator(esquema_salida)

    @classmethod
    def cargar(cls, dir_modelo: Path) -> ModeloAASIM:
        import joblib

        dir_modelo = Path(dir_modelo)
        man = json.loads((dir_modelo / "manifiesto.json").read_text(encoding="utf-8"))
        for nombre, h in man["sha256"].items():
            ruta = dir_modelo / nombre
            if not ruta.is_file():
                raise IntegridadError(f"{nombre} no existe en {dir_modelo}")
            if sha256_archivo(ruta) != h:
                raise IntegridadError(f"{nombre} no coincide con el manifiesto")
        for obligatorio in (
            "modelo.joblib",
            "esquema_entrada.json",
            "esquema_salida.json",
            "parametros_inferencia.json",
        ):
            if obligatorio not in man["sha256"]:
                raise IntegridadError(f"{obligatorio} no está sellado en el manifiesto")

        def _json(nombre: str) -> dict[str, Any]:
            return json.loads((dir_modelo / nombre).read_text(encoding="utf-8"))

        artefacto = joblib.load(dir_modelo / "modelo.joblib")
        restricciones = (
            _json("restricciones_uso.json").get("restricciones", [])
            if "restricciones_uso.json" in man["sha256"]
            else []
        )
        return cls(
            artefacto,
            _json("esquema_entrada.json"),
            _json("esquema_salida.json"),
            _json("parametros_inferencia.json"),
            man,
            restricciones,
        )

    @staticmethod
    def _cumple_restriccion(fila: dict[str, Any], r: dict[str, Any]) -> bool:
        if "condiciones" in r:
            conds = r["condiciones"] or []
            return bool(conds) and all(ModeloAASIM._cumple_restriccion(fila, c) for c in conds)
        campo = r.get("campo")
        if campo not in fila:
            return False
        v = fila[campo]
        if v is None or (isinstance(v, float) and v != v):
            return False
        if "valor" in r:
            return str(v) == str(r["valor"])
        if "rango" in r:
            lo, hi = (list(r["rango"]) + [None, None])[:2]
            try:
                x = float(v)
            except (TypeError, ValueError):
                return False
            return (lo is None or x >= float(lo)) and (hi is None or x < float(hi))
        return False

    @property
    def umbrales_hta(self) -> list[float]:
        return [float(u) for u in self.parametros.get("umbrales_hta", [140.0, 130.0])]

    def _categoria(self, pred: float) -> str:
        bordes = self.parametros.get("bordes_categoria", [120.0, 140.0])
        if pred < bordes[0]:
            return CATEGORIAS_PAS[0]
        if pred < bordes[1]:
            return CATEGORIAS_PAS[1]
        return CATEGORIAS_PAS[2]

    def _predecir_matriz(self, df: pd.DataFrame) -> np.ndarray:
        from src.modeling.pipeline import transformar

        X = transformar(self.artefacto["pipeline"], df[self.columnas]).to_numpy(dtype=float)
        return np.asarray(self.artefacto["estimador"].predict(X), dtype=float)

    def predecir(self, ventanas: pd.DataFrame) -> pd.DataFrame:
        from scipy.stats import norm

        n = len(ventanas)
        estado = np.array(["ok"] * n, dtype=object)
        motivo: list[str | None] = [None] * n
        advertencia: list[str | None] = [None] * n
        fuera: list[str | None] = [None] * n
        registros = ventanas.to_dict(orient="records")

        for i, fila in enumerate(registros):
            try:
                presentes = {
                    k: v
                    for k, v in fila_a_json(fila).items()
                    if not (isinstance(v, float) and v != v)
                }
                errores = sorted(
                    self._val_estricto.iter_errors(presentes), key=lambda e: list(e.path)
                )
                no_fin = valores_no_finitos(fila, self.columnas)
                faltan = [c for c in self.columnas if c not in fila]
                if faltan:
                    estado[i], motivo[i] = "rechazada", f"falta_feature:{','.join(faltan)}"
                    continue
                if no_fin:
                    estado[i], motivo[i] = "rechazada", f"valor_no_finito:{','.join(no_fin)}"
                    continue
                qf = fila.get("quality_flag")
                if qf is None or (isinstance(qf, float) and qf != qf):
                    estado[i], motivo[i] = "rechazada", "calidad_no_informada"
                    continue
                if errores:
                    campo = ".".join(str(p) for p in errores[0].path) or "fila"
                    estado[i], motivo[i] = "rechazada", f"entrada_invalida:{campo}"
                    continue
                if int(qf) != 0:
                    estado[i], motivo[i] = "rechazada", "calidad_senal"
                    continue
                fuera_rango = sorted(
                    {str(e.path[0]) for e in self._val_rango.iter_errors(presentes) if e.path}
                )
                if fuera_rango:
                    advertencia[i] = "fuera_de_rango_entrenamiento"
                    fuera[i] = ",".join(fuera_rango)
            except Exception as exc:  # noqa: BLE001
                estado[i], motivo[i] = "rechazada", f"error_validacion:{type(exc).__name__}"

        for i, fila in enumerate(registros):
            if estado[i] != "ok" or not self.restricciones:
                continue
            for r in self.restricciones:
                if not self._cumple_restriccion(fila, r):
                    continue
                texto = f"restriccion_uso:{r.get('motivo', 'sin_motivo')}"
                if r.get("efecto") == "rechazo":
                    estado[i], motivo[i] = "rechazada", texto
                    break
                advertencia[i] = texto if advertencia[i] is None else f"{advertencia[i]};{texto}"

        ok = estado == "ok"
        pred = np.full(n, np.nan)
        if ok.any():
            try:
                pred[ok] = self._predecir_matriz(ventanas.loc[ok])
            except Exception as exc:  # noqa: BLE001
                for i in np.flatnonzero(ok):
                    estado[i], motivo[i] = "rechazada", f"error_prediccion:{type(exc).__name__}"
                ok = estado == "ok"

        q90 = float(self.parametros.get("q_90", np.nan))
        sigma = float(self.parametros.get("sigma_residuos", np.nan))
        out = pd.DataFrame(index=ventanas.index)
        for c in ("subject_id", "win_index"):
            if c in ventanas.columns:
                out[c] = ventanas[c].to_numpy()
        out["sbp_pred_mmhg"] = np.where(ok, pred, np.nan)
        out["intervalo_90_li"] = np.where(ok, pred - q90, np.nan)
        out["intervalo_90_ls"] = np.where(ok, pred + q90, np.nan)
        for u in self.umbrales_hta:
            prob = 1.0 - norm.cdf((u - pred) / sigma) if sigma > 0 else np.full(n, np.nan)
            out[f"prob_hta_{int(u)}"] = np.where(ok, prob, np.nan)
        out["categoria"] = [self._categoria(p) if o else None for p, o in zip(pred, ok, strict=True)]
        out["estado"] = estado
        out["motivo_rechazo"] = motivo
        out["advertencia"] = advertencia
        out["campos_fuera_de_rango"] = fuera
        return out

    def a_registros(self, salida: pd.DataFrame) -> list[dict[str, Any]]:
        regs = []
        for fila in salida.to_dict(orient="records"):
            ok = fila["estado"] == "ok"
            r: dict[str, Any] = {
                "sbp_pred_mmhg": float(fila["sbp_pred_mmhg"]) if ok else None,
                "intervalo_90": (
                    [float(fila["intervalo_90_li"]), float(fila["intervalo_90_ls"])]
                    if ok and np.isfinite(fila["intervalo_90_li"])
                    else None
                ),
                "categoria": fila["categoria"] if ok else None,
                "estado": fila["estado"],
                "motivo_rechazo": None if pd.isna(fila["motivo_rechazo"]) else str(fila["motivo_rechazo"]),
                "advertencia": None if pd.isna(fila["advertencia"]) else str(fila["advertencia"]),
            }
            for u in self.umbrales_hta:
                v = fila[f"prob_hta_{int(u)}"]
                r[f"prob_hta_{int(u)}"] = float(v) if ok and np.isfinite(v) else None
            regs.append(r)
        return regs

    def validar_salida(self, salida: pd.DataFrame) -> list[str]:
        return [
            e.message for r in self.a_registros(salida) for e in self._val_salida.iter_errors(r)
        ]

    def predecir_senales(
        self,
        ecg: np.ndarray,
        ppg: np.ndarray | None,
        fs: float = 125.0,
        edad: Any = None,
        sexo: Any = None,
    ) -> pd.DataFrame:
        ecg = np.atleast_2d(np.asarray(ecg, dtype=np.float64))
        ppg_m = None if ppg is None else np.atleast_2d(np.asarray(ppg, dtype=np.float64))
        n = ecg.shape[0]

        def _por_ventana(v: Any) -> list[Any]:
            if v is None or np.ndim(v) == 0:
                return [None if v is None else v.item() if hasattr(v, "item") else v] * n
            arr = list(np.asarray(v).ravel())
            if len(arr) != n:
                raise ValueError(f"se esperaban {n} valores de edad/sexo, hay {len(arr)}")
            return [a.item() if hasattr(a, "item") else a for a in arr]

        edades, sexos = _por_ventana(edad), _por_ventana(sexo)
        filas = [
            features_de_ventana(
                ecg[j], None if ppg_m is None else ppg_m[j], fs, edades[j], sexos[j]
            )
            for j in range(n)
        ]
        return self.predecir(pd.DataFrame(filas))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AASIM - inferencia con el modelo empaquetado")
    p.add_argument("--modelo", type=Path, required=True, help="carpeta del artefacto")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--entrada", type=Path, help="CSV con una ventana (features) por fila")
    g.add_argument("--senales", type=Path, help="npz con 'ecg' y 'ppg' (n x muestras)")
    p.add_argument("--fs", type=float, default=125.0)
    p.add_argument(
        "--edad", type=float, default=None,
        help="edad (años) para todas las ventanas de --senales si el npz no trae 'edad'",
    )
    p.add_argument(
        "--sexo", choices=("M", "F"), default=None,
        help="sexo para todas las ventanas de --senales si el npz no trae 'sexo'",
    )
    p.add_argument("--salida", type=Path, required=True)
    args = p.parse_args(argv)

    try:
        modelo = ModeloAASIM.cargar(args.modelo)
    except IntegridadError as exc:
        print(f"ERROR de integridad: {exc}", file=sys.stderr)
        return 2
    if args.entrada is not None:
        salida = modelo.predecir(pd.read_csv(args.entrada))
    else:
        with np.load(args.senales, allow_pickle=False) as z:
            ecg = z["ecg"]
            ppg = z["ppg"] if "ppg" in z.files else None
            edad = z["edad"] if "edad" in z.files else args.edad
            sexo = z["sexo"].astype(str) if "sexo" in z.files else args.sexo
        salida = modelo.predecir_senales(ecg, ppg, args.fs, edad=edad, sexo=sexo)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    salida.to_csv(args.salida, index=False)
    n_ok = int((salida["estado"] == "ok").sum())
    print(f"[inferencia] {n_ok}/{len(salida)} ventanas con predicción -> {args.salida}")
    print(f"[inferencia] {DECLARACION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
