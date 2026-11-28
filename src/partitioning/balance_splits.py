from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

DELTA_PAS_MAX_MMHG: float = 3.0
FRAC_HIPERTENSOS_MIN: float = 0.20


class DesbalanceParticionError(RuntimeError):
    pass


def calcular_balance_splits(splits_dir: Path) -> dict[str, Any]:
    particiones = ("train", "val", "test")
    datos: dict[str, pd.DataFrame] = {}

    for part in particiones:
        carpeta = splits_dir / part
        if not carpeta.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de partición: {carpeta}")
        archivos = list(carpeta.glob("*/ventanas.csv"))
        if not archivos:
            raise FileNotFoundError(f"No hay archivos ventanas.csv en {carpeta}")
        df_part = pd.concat([pd.read_csv(f) for f in archivos], ignore_index=True)
        if {"quality_flag", "label_reason_code"} <= set(df_part.columns):
            df_part = df_part[
                (df_part["quality_flag"] == 0) & (df_part["label_reason_code"] == 0)
            ]
        datos[part] = df_part

    resumen: dict[str, Any] = {}
    sbp_medias: dict[str, float] = {}
    pct_hipertensos: dict[str, float] = {}

    for part in particiones:
        df = datos[part]
        pacs = df.groupby("subject_id")
        sbp_pac = pacs["sbp_mmhg"].median()
        n_pacs = len(sbp_pac)
        n_ventanas = len(df)
        n_hiper = int((sbp_pac >= 140.0).sum())
        frac_hiper = float(n_hiper / n_pacs) if n_pacs > 0 else 0.0

        sbp_medias[part] = float(sbp_pac.mean())
        pct_hipertensos[part] = frac_hiper

        fuentes = df.groupby("subject_id")["source"].first().value_counts().to_dict()
        sexo = df.groupby("subject_id")["biological_sex"].first().value_counts().to_dict()
        edad = df.groupby("subject_id")["age"].first()

        resumen[part] = {
            "n_pacientes": n_pacs,
            "n_ventanas": n_ventanas,
            "sbp_paciente_media": float(sbp_pac.mean()),
            "sbp_paciente_sd": float(sbp_pac.std(ddof=1)) if n_pacs > 1 else 0.0,
            "sbp_paciente_p25": float(sbp_pac.quantile(0.25)),
            "sbp_paciente_mediana": float(sbp_pac.median()),
            "sbp_paciente_p75": float(sbp_pac.quantile(0.75)),
            "n_hipertensos_140": n_hiper,
            "fraccion_hipertensos_140": frac_hiper,
            "fraccion_hipertensos_130": float((sbp_pac >= 130.0).sum() / n_pacs) if n_pacs > 0 else 0.0,
            "distribucion_fuentes": fuentes,
            "distribucion_sexo": sexo,
            "edad_media": float(edad.mean()) if not edad.empty else float("nan"),
        }

    delta_val = abs(sbp_medias["val"] - sbp_medias["train"])
    delta_test = abs(sbp_medias["test"] - sbp_medias["train"])

    cumple_delta_pas = (delta_val <= DELTA_PAS_MAX_MMHG) and (delta_test <= DELTA_PAS_MAX_MMHG)
    cumple_hipertension = all(pct >= FRAC_HIPERTENSOS_MIN for pct in pct_hipertensos.values())

    balance_ok = cumple_delta_pas and cumple_hipertension

    diagnostico = {
        "criterio_delta_pas_max_3mmhg": bool(cumple_delta_pas),
        "delta_val_vs_train_mmhg": float(delta_val),
        "delta_test_vs_train_mmhg": float(delta_test),
        "criterio_hipertension_min_20pct": bool(cumple_hipertension),
        "fraccion_hipertensos_por_split": pct_hipertensos,
        "balance_global_ok": bool(balance_ok),
        "particiones": resumen,
    }

    n_pac = {p: datos[p]["subject_id"].nunique() for p in particiones}
    n_hta = sum(
        int((datos[p].groupby("subject_id")["sbp_mmhg"].median() >= 140).sum())
        for p in particiones
    )
    diagnostico["n_hipertensos_total"] = n_hta
    diagnostico["criterio_volumen_ok"] = bool(n_hta >= 150 and n_pac["train"] >= 250)
    return diagnostico


def generar_reporte_balance(
    splits_dir: Path, salida_json: Path, exigir_criterio: bool = True
) -> dict[str, Any]:
    diag = calcular_balance_splits(splits_dir)
    salida_json.parent.mkdir(parents=True, exist_ok=True)
    with open(salida_json, "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2, ensure_ascii=False)

    if exigir_criterio and not diag["balance_global_ok"]:
        msg = (
            f"Fallo de balance en particiones:\n"
            f"  - Delta PAS val vs train: {diag['delta_val_vs_train_mmhg']:.2f} mmHg (tope 3.0)\n"
            f"  - Delta PAS test vs train: {diag['delta_test_vs_train_mmhg']:.2f} mmHg (tope 3.0)\n"
            f"  - % Hipertensos: {diag['fraccion_hipertensos_por_split']}"
        )
        raise DesbalanceParticionError(msg)
    return diag


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Genera reporte de balance de splits (B4).")
    p.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    p.add_argument("--out", type=Path, default=Path("data/splits/balance.json"))
    p.add_argument(
        "--sin-fallo", action="store_true", help="no detiene el proceso si no cumple los criterios"
    )
    args = p.parse_args(argv)

    try:
        diag = generar_reporte_balance(args.splits_dir, args.out, exigir_criterio=not args.sin_fallo)
        print(f"[balance] Reporte guardado en {args.out}")
        print(f"  Balance OK: {diag['balance_global_ok']}")
        print(f"  Delta PAS (val - train): {diag['delta_val_vs_train_mmhg']:.2f} mmHg")
        print(f"  Delta PAS (test - train): {diag['delta_test_vs_train_mmhg']:.2f} mmHg")
        print(f"  Volumen OK (>=150 HTA, >=250 train): {diag['criterio_volumen_ok']}")
        return 0
    except DesbalanceParticionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR de ejecución: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
