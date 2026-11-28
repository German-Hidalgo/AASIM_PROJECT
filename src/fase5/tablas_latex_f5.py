from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from src.evaluation.registro import sha256_archivo
from src.evaluation.tablas_latex import COLORES, PENDIENTE, esc, ic, num, tabla_latex
from src.fase5.config_fase5 import OK, ConfigFase5, cargar_json, escribir_json_atomico

COLOR_DECISION = {
    "GO": r"\textcolor{green!50!black}{\textbf{GO}}",
    "GO_CONDICIONAL": r"\textcolor{orange}{\textbf{GO\_CONDICIONAL}}",
    "NO_GO": r"\textcolor{red}{\textbf{NO\_GO}}",
}


def _escribir(cfg: ConfigFase5, nombre: str, contenido: str) -> Path:
    cfg.tabla_dir.mkdir(parents=True, exist_ok=True)
    ruta = cfg.tabla_dir / nombre
    ruta.write_text(contenido, encoding="utf-8")
    return ruta


def tabla_estratificacion(cfg: ConfigFase5) -> Path:
    est = cargar_json(cfg.out_dir / "estratificacion.json") or {}
    filas = []
    for conj, res in (est.get("conjuntos") or {}).items():
        if not isinstance(res, dict):
            filas.append([esc(conj), PENDIENTE] + ["--"] * 6)
            continue
        for var, v in res.items():
            if not isinstance(v, dict) or "estratos" not in v:
                continue
            het = v.get("heterogeneidad") or {}
            for e, f in v["estratos"].items():
                if f.get("estado") == "suprimido" or f.get("n_pacientes", 0) < cfg.min_celda_publicable:
                    continue
                h = het.get(e) or {}
                filas.append([
                    esc(conj), esc(var), esc(e), str(int(f["n_pacientes"])),
                    ic(f.get("mae_ic")) if f.get("mae_ic") else num(f.get("mae")),
                    num(f.get("sesgo")), num(f.get("cobertura")),
                    esc(f.get("estado", "")) + (r" \textbf{(peor)}" if h.get("peor_que_resto") else ""),
                ])
    return _escribir(cfg, "tabla_estratificacion.tex", tabla_latex(
        "lllrlrrl", ["Conj.", "Variable", "Estrato", "n pac.", "MAE [IC 95\\%]", "Sesgo", "Cobert.", "Estado"],
        filas, "Evaluación estratificada por paciente (estratos con $<$5 pacientes suprimidos)", "tab:estratificacion"))


def tabla_confusion(cfg: ConfigFase5) -> Path:
    cla = cargar_json(cfg.out_dir / "clasificacion.json") or {}
    crit = ((cla.get("parametros_congelados") or {}).get("criterio_operativo")) or "sens_090"
    filas = []
    for conj, res in (cla.get("conjuntos") or {}).items():
        if not isinstance(res, dict):
            filas.append([esc(conj), PENDIENTE] + ["--"] * 5)
            continue
        for u, por_crit in (res.get("binaria") or {}).items():
            c = (por_crit.get(crit) or {}).get("paciente") or {}
            m = c.get("matriz") or {}
            filas.append([esc(conj), f"HTA $\\geq$ {u}", f"{m.get('vp', '--')}/{m.get('fp', '--')}/{m.get('fn', '--')}/{m.get('vn', '--')}",
                          num(c.get("sensibilidad")), num(c.get("especificidad")), num(c.get("vpp")), num(c.get("vpn"))])
        t3 = res.get("tres_clases") or {}
        filas.append([esc(conj), "3 clases (bordes fijos)", f"n={t3.get('n_pacientes', '--')}",
                      "kappa " + num(t3.get("kappa_cuadratico")), "cruce " + num(t3.get("tasa_cruce_grave"), ".3f"), "--", "--"])
    return _escribir(cfg, "tabla_confusion.tex", tabla_latex(
        "llcllll", ["Conj.", "Tarea", "VP/FP/FN/VN", "Sens.", "Espec.", "VPP", "VPN"], filas,
        f"Matrices de confusión por paciente al corte congelado ({esc(crit)})", "tab:confusion"))


def tabla_lift_gain_tex(cfg: ConfigFase5) -> Path:
    cla = cargar_json(cfg.out_dir / "clasificacion.json") or {}
    filas = []
    for conj, res in (cla.get("conjuntos") or {}).items():
        if not isinstance(res, dict):
            continue
        for ev, r in (res.get("eventos_raros") or {}).items():
            if r.get("estado") != "ok":
                filas.append([esc(conj), esc(ev), num(r.get("prevalencia"), ".3f"), esc(r.get("estado", "")), "--", "--", "--"])
                continue
            filas.append([esc(conj), esc(ev), num(r.get("prevalencia"), ".3f"), num(r.get("ap")),
                          ic(r.get("lift_10")), ic(r.get("gain_10")), ic(r.get("gain_20"))])
    return _escribir(cfg, "tabla_lift_gain.tex", tabla_latex(
        "llrllll", ["Conj.", "Evento", "Prev.", "AP", "Lift@10\\%", "Gain@10\\%", "Gain@20\\%"], filas,
        "Lift y gain de eventos raros (por paciente; IC 95\\%)", "tab:lift_gain"))


def tabla_go_no_go(cfg: ConfigFase5) -> Path:
    dec = cargar_json(cfg.decision) or {}
    filas = [[esc(f["criterio"]), esc(f.get("fuente", "")), "sí" if f.get("bloqueante") else "no",
              COLORES.get(f.get("color", "pendiente"), PENDIENTE),
              esc(f.get("valor")) if isinstance(f.get("valor"), str) else num(f.get("valor"))]
             for f in dec.get("criterios", [])]
    t = tabla_latex("lllll", ["Criterio", "Fuente", "Bloq.", "Color", "Valor"], filas,
                    "Criterios del go/no-go", "tab:go_no_go")
    cab = [
        ["Decisión propuesta", COLOR_DECISION.get(dec.get("decision_propuesta"), PENDIENTE)],
        ["Estado", esc(dec.get("estado", "")) or PENDIENTE],
        ["Decisión final (firmada)", COLOR_DECISION.get(dec.get("decision_final"), PENDIENTE)],
        ["Hash de evidencia", r"\texttt{" + esc(str(dec.get("hash_evidencia", ""))[:16]) + r"\ldots}" if dec else PENDIENTE],
        ["Techo regulatorio", esc(dec.get("techo_regulatorio", "")) or PENDIENTE],
    ]
    t0 = tabla_latex("lp{8cm}", ["Campo", "Valor"], cab, "Decisión go/no-go", "tab:decision")
    return _escribir(cfg, "tabla_go_no_go.tex", t0 + "\n" + t)


def tabla_mitigacion(cfg: ConfigFase5) -> Path:
    plan = cargar_json(cfg.out_dir / "plan_mitigacion.json") or {}
    filas = [[esc(a["id"]), esc(a["riesgo"]), esc(a["tipo"]), esc(a["responsable"]), esc(a["plazo"]),
              esc(a["metrica_verificacion"])] for a in plan.get("acciones", [])]
    return _escribir(cfg, "tabla_mitigacion.tex", tabla_latex(
        "lp{4cm}llp{2.2cm}p{4cm}", ["Id", "Riesgo", "Tipo", "Resp.", "Plazo", "Verificación"], filas,
        "Plan de mitigación (detalle en plan\\_mitigacion.md)", "tab:mitigacion"))


def construir_resumen(cfg: ConfigFase5) -> dict[str, Any]:
    dec = cargar_json(cfg.decision) or {}
    est = cargar_json(cfg.out_dir / "estratificacion.json") or {}
    cla = cargar_json(cfg.out_dir / "clasificacion.json") or {}
    eventos = {}
    for conj, res in (cla.get("conjuntos") or {}).items():
        if isinstance(res, dict):
            eventos[conj] = {ev: r.get("estado") for ev, r in (res.get("eventos_raros") or {}).items()}
    return {
        "decision_propuesta": dec.get("decision_propuesta", "pendiente"),
        "estado_firma": dec.get("estado", "pendiente"),
        "decision_final": dec.get("decision_final"),
        "despliegue": (
            "habilitado (sandbox)"
            if dec.get("estado") == "DECIDIDO" and dec.get("decision_final") in ("GO", "GO_CONDICIONAL")
            else "no habilitado"
        ),
        "n_estratos_problema": len(est.get("estratos_problema", [])),
        "eventos_raros": eventos,
        "resumen_fase4": {
            "ruta": str(cfg.resumen_fase4),
            "sha256": sha256_archivo(cfg.resumen_fase4) if cfg.resumen_fase4.is_file() else None,
        },
    }


def generar_todas(cfg: ConfigFase5) -> list[Path]:
    cfg.preparar()
    ruta = escribir_json_atomico(cfg.out_dir / "resumen_fase5.json", construir_resumen(cfg))
    return [
        tabla_estratificacion(cfg),
        tabla_confusion(cfg),
        tabla_lift_gain_tex(cfg),
        tabla_go_no_go(cfg),
        tabla_mitigacion(cfg),
        ruta,
    ]


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso

    argparse.ArgumentParser(description="Fase 5 - Paso 5: tablas y resumen").parse_args(argv)
    cfg = ConfigFase5()
    rutas = generar_todas(cfg)
    registrar_paso(cfg.fase4, "tablas_f5", {}, {}, rutas, fase=5)
    for r in rutas:
        print(f"[tablas_f5] {r}")
    return OK


if __name__ == "__main__":
    sys.exit(main())
