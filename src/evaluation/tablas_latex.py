from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from src.evaluation.config_fase4 import ConfigFase4, cargar_json, guardar_json, leer_escalera

PENDIENTE = r"\textit{pendiente}"
COLORES = {
    "verde": r"\textcolor{green!50!black}{\textbf{verde}}",
    "amarillo": r"\textcolor{orange}{\textbf{amarillo}}",
    "rojo": r"\textcolor{red}{\textbf{rojo}}",
    "pendiente": PENDIENTE,
}


def esc(texto: Any) -> str:
    marca = "\x00BARRA\x00"
    s = str(texto).replace("\\", marca)
    for a, b in (
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        (">=", r"$\geq$"),
        ("<=", r"$\leq$"),
    ):
        s = s.replace(a, b)
    return s.replace(marca, r"\textbackslash{}")


def num(x: Any, fmt: str = ".2f") -> str:
    if isinstance(x, bool):
        return "sí" if x else "no"
    if isinstance(x, int) and fmt != "d":
        return str(x)
    if isinstance(x, int | float) and x == x:
        return format(x, fmt)
    return PENDIENTE


def ic(d: Any, fmt: str = ".2f") -> str:
    if not isinstance(d, dict) or d.get("est") is None:
        return PENDIENTE
    if d.get("li") is None:
        return num(d["est"], fmt)
    return f"{num(d['est'], fmt)} [{num(d['li'], fmt)}, {num(d['ls'], fmt)}]"


def n_pacientes(n: Any, minimo: int) -> str:
    if not isinstance(n, int | float):
        return PENDIENTE
    return f"$<${minimo}" if n < minimo else str(int(n))


def tabla_latex(
    columnas: str, cabecera: list[str], filas: list[list[str]], titulo: str, etiqueta: str
) -> str:
    cuerpo = "\n".join(" & ".join(f) + r" \\" for f in filas) if filas else (
        r"\multicolumn{" + str(len(cabecera)) + "}{c}{" + PENDIENTE + r"} \\"
    )
    return "\n".join(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\small",
            rf"\caption{{{titulo}}}",
            rf"\label{{{etiqueta}}}",
            rf"\begin{{tabular}}{{{columnas}}}",
            r"\toprule",
            " & ".join(cabecera) + r" \\",
            r"\midrule",
            cuerpo,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


_tabla = tabla_latex


def _escribir(cfg: ConfigFase4, nombre: str, contenido: str) -> Path:
    cfg.tabla_dir.mkdir(parents=True, exist_ok=True)
    ruta = cfg.tabla_dir / nombre
    ruta.write_text(contenido, encoding="utf-8")
    return ruta


def tabla_experimentos(cfg: ConfigFase4) -> Path:
    rep = cargar_json(cfg.out_dir / "reporte_experimentos.json") or {}
    r = rep.get("reproducibilidad") or {}
    sem = r.get("sensibilidad_semilla") or {}
    filas = [
        ["Reproducible (misma semilla)", num(r.get("reproducible"))],
        ["$|\\Delta$MAE$|$ entre dos corridas", num(r.get("diferencia_abs"), ".2e")],
        ["MAE por paciente, 5 semillas (media)", num(sem.get("media"))],
        ["MAE por paciente, 5 semillas (DE)", num(sem.get("de"))],
        ["Corridas registradas", num(rep.get("n_corridas"), "d") if rep else PENDIENTE],
        ["Alertas (git sucio / semilla)", num(len(rep.get("alertas", [])), "d") if rep else PENDIENTE],
        ["Commit de git", esc((rep.get("entorno") or {}).get("git_commit", "")[:8]) or PENDIENTE],
    ]
    t1 = _tabla("lr", ["Concepto", "Valor"], filas, "Reproducibilidad y trazabilidad", "tab:experimentos")
    corridas = [c for c in rep.get("corridas", []) if c.get("fase") == 4][-10:]
    filas2 = [
        [esc(c["id"]), esc(c.get("paso", "")), num(c.get("semilla"), "d"), esc(c.get("hash_codigo", "")), esc(c.get("git_commit", ""))]
        for c in corridas
    ]
    t2 = _tabla("lllll", ["Id", "Paso", "Semilla", "Código", "Commit"], filas2,
                "Últimas corridas de la Fase 4 (registro append-only)", "tab:corridas")
    return _escribir(cfg, "tabla_experimentos.tex", t1 + "\n" + t2)


def tabla_discriminacion(cfg: ConfigFase4) -> Path:
    cur = cargar_json(cfg.out_dir / "curvas.json") or {}
    filas = []
    for conjunto, por_u in (cur.get("discriminacion") or {}).items():
        for u, d in por_u.items():
            for nivel in ("por_paciente", "por_ventana"):
                m = d.get(nivel) or {}
                filas.append([
                    esc(conjunto), f"$\\geq$ {u}", "paciente" if nivel == "por_paciente" else "ventana",
                    ic(m.get("auc")), ic(m.get("ap")),
                    num(d.get("prevalencia_paciente" if nivel == "por_paciente" else "prevalencia_ventana")),
                ])
    if cur and cur.get("test", "").startswith("pendiente"):
        filas.append(["test", "--", "--", PENDIENTE, PENDIENTE, PENDIENTE])
    return _escribir(cfg, "tabla_discriminacion.tex", _tabla(
        "lllccc", ["Conjunto", "HTA", "Nivel", "AUC [IC 95\\%]", "AP [IC 95\\%]", "Prevalencia"], filas,
        "Discriminación de HTA usando la PAS predicha como puntaje", "tab:discriminacion"))


def tabla_desempeno(cfg: ConfigFase4) -> Path:
    tec = cargar_json(cfg.out_dir / "validez_tecnica.json") or {}
    filas = []
    for conjunto, d in (tec.get("desempeno") or {}).items():
        if not isinstance(d, dict):
            filas.append([esc(conjunto)] + [PENDIENTE] * 7)
            continue
        p, v = d.get("por_paciente", {}), d.get("por_ventana", {})
        filas.append([
            esc(conjunto), ic(p.get("mae_paciente")), ic(v.get("mae")), ic(v.get("me_sesgo")),
            ic(v.get("sd_error")), ic(p.get("r_pearson")), esc((d.get("bhs_marco") or {}).get("grado", "")) or PENDIENTE,
            num(d.get("cociente_mae_vs_dummy")),
        ])
    t1 = _tabla("lccccccc", ["Conjunto", "MAE paciente", "MAE ventana", "Sesgo", "DE error", "r (pac.)", "BHS", "MAE/dummy"],
                filas, "Desempeño (mmHg; IC 95\\% bootstrap por paciente)", "tab:desempeno")
    inc = tec.get("incertidumbre") or {}
    par = tec.get("parametros_inferencia") or {}
    test = inc.get("test")
    filas2 = [
        ["$q_{90}$ conformal (ponderado por ventana)", num(par.get("q_90"))],
        ["$q_{90}$ por paciente (máximo)", num(par.get("q_90_por_paciente_max"))],
        ["$\\sigma$ de residuos OOF", num(par.get("sigma_residuos"))],
        ["Ancho del intervalo (mmHg)", num(inc.get("ancho_intervalo_mmhg"))],
        ["Cobertura en test (ventana)", num(test.get("cobertura_ventana")) if isinstance(test, dict) else PENDIENTE],
        ["Cobertura en test (paciente)", num(test.get("cobertura_paciente")) if isinstance(test, dict) else PENDIENTE],
    ]
    t2 = _tabla("lr", ["Incertidumbre", "Valor"], filas2, "Intervalo de predicción del 90\\% (conformal agrupado)", "tab:incertidumbre")
    return _escribir(cfg, "tabla_desempeno.tex", t1 + "\n" + t2)


def tabla_umbrales(cfg: ConfigFase4) -> Path:
    clin = cargar_json(cfg.out_dir / "validez_clinica.json") or {}
    filas = []
    for u, por_conj in (clin.get("por_umbral") or {}).items():
        for conjunto, r in por_conj.items():
            for crit in ("youden", "sens_090", "costo_min"):
                c = r.get(crit) or {}
                m = c.get("por_paciente") or {}
                filas.append([
                    f"$\\geq$ {u}", esc(conjunto), esc(crit), num(c.get("corte_mmhg"), ".1f"),
                    ic(m.get("sensibilidad")), ic(m.get("especificidad")), ic(m.get("vpp")), ic(m.get("vpn")),
                ])
    return _escribir(cfg, "tabla_umbrales.tex", _tabla(
        "lllcllll", ["HTA", "Conjunto", "Criterio", "Corte", "Sens.", "Espec.", "VPP", "VPN"], filas,
        "Cortes congelados con OOF y su desempeño por paciente (IC 95\\%)", "tab:umbrales"))


def tabla_equidad(cfg: ConfigFase4) -> Path:
    exp = cargar_json(cfg.out_dir / "explicabilidad.json") or {}
    minimo = cfg.min_celda_publicable
    filas = []
    for conjunto, eq in (exp.get("equidad") or {}).items():
        for var, grupos in (eq.get("subgrupos") or {}).items():
            for g, f in grupos.items():
                n = f.get("n_pacientes")
                suprimir = isinstance(n, int | float) and n < minimo
                filas.append([
                    esc(conjunto), esc(var), esc(g), n_pacientes(n, minimo),
                    "--" if suprimir else num(f.get("mae")),
                    "--" if suprimir else num(f.get("sesgo")),
                    "--" if suprimir else num(f.get("cobertura")),
                    "--" if suprimir else num(f.get("sensibilidad")),
                    esc(f.get("estado", "")),
                ])
    t1 = _tabla("lllrrrrrl", ["Conj.", "Variable", "Grupo", "n pac.", "MAE", "Sesgo", "Cobert.", "Sens.", "Estado"],
                filas, "Equidad por subgrupo (por paciente; celdas con $<$5 pacientes suprimidas)", "tab:equidad")
    filas2 = []
    for conjunto, eq in (exp.get("equidad") or {}).items():
        r = eq.get("resumen") or {}
        filas2.append([esc(conjunto), num(r.get("max_cociente_disparidad")), num(r.get("cumple_disparidad")),
                       num(r.get("max_diferencia_igualdad_oportunidad")), num(r.get("cumple_igualdad_oportunidad"))])
    t2 = _tabla("lcccc", ["Conjunto", "Disparidad MAE", "$\\leq$ 1.25", "Igualdad oport.", "$\\leq$ 0.10"],
                filas2, "Criterios de equidad (sin el estrato de PAS)", "tab:equidad_criterios")
    return _escribir(cfg, "tabla_equidad.tex", t1 + "\n" + t2)


def tabla_riesgos(cfg: ConfigFase4) -> Path:
    rie = cargar_json(cfg.out_dir / "riesgos.json") or {}
    filas = [
        [esc(f["riesgo"]), esc(f["categoria"]), str(f["p"]), str(f["s"]), esc(f["responsable"]), esc(f["estado"])]
        for f in rie.get("matriz_riesgos", [])
    ]
    return _escribir(cfg, "tabla_riesgos.tex", _tabla(
        "p{5cm}lcccl", ["Riesgo", "Categoría", "P", "S", "Responsable", "Estado"], filas,
        "Matriz de riesgos (detalle y evidencia en riesgos\\_fase4.md)", "tab:riesgos"))


def tabla_empaquetado(cfg: ConfigFase4) -> Path:
    emp = cargar_json(cfg.out_dir / "empaquetado.json") or {}
    par = emp.get("parametros_inferencia") or {}
    filas = [
        ["Versión", esc(emp.get("version", "")) or PENDIENTE],
        ["Escalón", esc(emp.get("escalon", "")) or PENDIENTE],
        ["Origen del modelo", esc(emp.get("origen_modelo", "")) or PENDIENTE],
        ["Tamaño del artefacto (kB)", num((emp.get("tamano_artefacto_bytes") or float("nan")) / 1024, ".1f")],
        ["$q_{90}$ (mmHg)", num(par.get("q_90"))],
        ["$\\sigma$ residuos (mmHg)", num(par.get("sigma_residuos"))],
    ]
    return _escribir(cfg, "tabla_empaquetado.tex", _tabla("ll", ["Campo", "Valor"], filas, "Artefacto empaquetado", "tab:empaquetado"))


def _color(valor: float | None, verde, amarillo) -> str:
    if valor is None or valor != valor:
        return "pendiente"
    if verde(valor):
        return "verde"
    if amarillo(valor):
        return "amarillo"
    return "rojo"


def construir_resumen(cfg: ConfigFase4) -> dict[str, Any]:
    tec = cargar_json(cfg.out_dir / "validez_tecnica.json") or {}
    cur = cargar_json(cfg.out_dir / "curvas.json") or {}
    exp = cargar_json(cfg.out_dir / "explicabilidad.json") or {}
    rie = cargar_json(cfg.out_dir / "riesgos.json") or {}
    rep = cargar_json(cfg.out_dir / "reporte_experimentos.json") or {}

    des = tec.get("desempeno") or {}
    base_des = "test" if isinstance(des.get("test"), dict) else "dev_oof"
    cociente = (des.get(base_des) or {}).get("cociente_mae_vs_dummy") if isinstance(des.get(base_des), dict) else None

    disc = cur.get("discriminacion") or {}
    base_auc = "test" if "test" in disc else "dev"
    auc = ((disc.get(base_auc) or {}).get("140") or {}).get("por_paciente", {}).get("auc") or {}
    auc_est, auc_li = auc.get("est"), auc.get("li")

    cob = (tec.get("incertidumbre") or {}).get("test")
    cob_v = cob.get("cobertura_ventana") if isinstance(cob, dict) else None

    eq = exp.get("equidad") or {}
    base_eq = "test" if "test" in eq else "dev"
    res_eq = (eq.get(base_eq) or {}).get("resumen") or {}

    ids = (rie.get("privacidad") or {}).get("ids_encontrados")
    repro = (rep.get("reproducibilidad") or {}).get("reproducible")

    criterios = {
        "mae_paciente_vs_dummy": {
            "valor": cociente, "base": base_des,
            "color": _color(cociente, lambda v: v <= 0.85, lambda v: v <= 0.95),
            "regla": "verde <= 0.85x; amarillo <= 0.95x; rojo > 0.95x",
        },
        "auc_hta_140_paciente": {
            "valor": auc_est, "ic_inferior": auc_li, "base": base_auc,
            "color": (
                "pendiente" if auc_est is None
                else "verde" if auc_est >= 0.70 and (auc_li or 0) >= 0.60
                else "amarillo" if auc_est >= 0.65 else "rojo"
            ),
            "regla": "verde >= 0.70 y IC inf >= 0.60; amarillo >= 0.65; rojo < 0.65",
        },
        "cobertura_intervalo_90": {
            "valor": cob_v, "base": "test",
            "color": _color(cob_v, lambda v: 0.85 <= v <= 0.95, lambda v: 0.80 <= v <= 0.97),
            "regla": "verde 0.85-0.95; amarillo 0.80-0.97; rojo fuera",
        },
        "disparidad_mae": {
            "valor": res_eq.get("max_cociente_disparidad"), "base": base_eq,
            "color": _color(res_eq.get("max_cociente_disparidad"), lambda v: v <= 1.25, lambda v: v <= 1.5),
            "regla": "verde <= 1.25; amarillo <= 1.5; rojo > 1.5",
        },
        "igualdad_oportunidad": {
            "valor": res_eq.get("max_diferencia_igualdad_oportunidad"), "base": base_eq,
            "color": _color(res_eq.get("max_diferencia_igualdad_oportunidad"), lambda v: v <= 0.10, lambda v: v <= 0.20),
            "regla": "verde <= 0.10; amarillo <= 0.20; rojo > 0.20",
        },
        "privacidad_ids": {
            "valor": len(ids) if isinstance(ids, list) else None,
            "color": "pendiente" if ids is None else ("verde" if not ids else "rojo"),
            "regla": "verde 0; rojo > 0",
        },
        "reproducibilidad": {
            "valor": repro,
            "color": "pendiente" if repro is None else ("verde" if repro else "rojo"),
            "regla": "verde sí; rojo no",
        },
    }
    escalera = leer_escalera(cfg)
    criterios["escalera_aprobo_modelo"] = {
        "valor": escalera.get("modelo_seleccionado"),
        "color": (
            "pendiente" if not escalera
            else ("verde" if escalera.get("modelo_seleccionado") else "rojo")
        ),
        "regla": "verde si la escalera eligió un escalón; rojo si ninguno cumplió",
    }
    colores = [c["color"] for c in criterios.values()]
    return {
        "criterios": criterios,
        "n_verde": colores.count("verde"),
        "n_amarillo": colores.count("amarillo"),
        "n_rojo": colores.count("rojo"),
        "n_pendiente": colores.count("pendiente"),
        "test_evaluado": base_des == "test",
        "nota": "Entrada de la decisión go/no-go de la Fase 5.",
    }


NOMBRES_CRITERIOS = {
    "mae_paciente_vs_dummy": "MAE paciente vs dummy",
    "auc_hta_140_paciente": "AUC HTA $\\geq$ 140 (paciente)",
    "cobertura_intervalo_90": "Cobertura del intervalo del 90\\%",
    "disparidad_mae": "Disparidad del MAE",
    "igualdad_oportunidad": "Igualdad de oportunidad",
    "privacidad_ids": "Privacidad (IDs encontrados)",
    "reproducibilidad": "Reproducibilidad",
    "escalera_aprobo_modelo": "Escalera aprobó un modelo",
}


def tabla_semaforo(cfg: ConfigFase4, resumen: dict[str, Any]) -> Path:
    filas = []
    for clave, c in resumen["criterios"].items():
        valor = c.get("valor")
        filas.append([NOMBRES_CRITERIOS[clave], esc(valor) if isinstance(valor, str) else num(valor),
                      esc(c.get("base", "--")), COLORES[c["color"]], esc(c["regla"])])
    return _escribir(cfg, "tabla_semaforo.tex", _tabla(
        "lcccp{5.5cm}", ["Criterio", "Valor", "Base", "Semáforo", "Regla"], filas,
        "Semáforo de la Fase 4 (entrada del go/no-go de la Fase 5)", "tab:semaforo"))


def generar_todas(cfg: ConfigFase4) -> list[Path]:
    resumen = construir_resumen(cfg)
    ruta_res = guardar_json(cfg.out_dir / "resumen_fase4.json", resumen)
    return [
        tabla_experimentos(cfg),
        tabla_discriminacion(cfg),
        tabla_desempeno(cfg),
        tabla_umbrales(cfg),
        tabla_equidad(cfg),
        tabla_riesgos(cfg),
        tabla_empaquetado(cfg),
        tabla_semaforo(cfg, resumen),
        ruta_res,
    ]


def main(argv: list[str] | None = None) -> int:
    from src.evaluation.registro import registrar_paso

    argparse.ArgumentParser(description="Fase 4 - Paso 9: tablas LaTeX y semáforo").parse_args(argv)
    cfg = ConfigFase4()
    cfg.preparar()
    rutas = generar_todas(cfg)
    resumen = cargar_json(cfg.out_dir / "resumen_fase4.json") or {}
    registrar_paso(
        cfg,
        "tablas",
        {k: resumen.get(k) for k in ("n_verde", "n_amarillo", "n_rojo", "n_pendiente")},
        {},
        rutas,
    )
    for r in rutas:
        print(f"[tablas] {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
