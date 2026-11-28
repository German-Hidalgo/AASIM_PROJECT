from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

OK, OMITIDO, FALLO = "ok", "omitido", "falló"
OK_CON_AVISO = "ok·aviso"
CODIGO_OMITIDO = 3
CODIGO_ALERTA = 4


@dataclass(frozen=True)
class Contexto:
    pulsedb: Path
    n_por_fuente: int
    k_ventanas: int
    partes: int
    semilla: int
    forzar: bool
    sin_latex: bool
    sin_pruebas: bool
    pasos_pedidos: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Paso:
    fase: int
    nombre: str
    descripcion: str
    accion: Callable[[Contexto], str]


def _py(*args: str) -> list[str]:
    return [sys.executable, "-m", *args]


def _correr(cmd: list[str]) -> str:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, cwd=RAIZ, check=False)
    return OK if r.returncode == 0 else FALLO


def _faltan(*herramientas: str) -> list[str]:
    return [h for h in herramientas if shutil.which(h) is None]


def _latex(ctx: Contexto, cmds: list[list[str]], herramientas: tuple[str, ...]) -> str:
    if ctx.sin_latex:
        print("  (se omite: --sin-latex)", flush=True)
        return OMITIDO
    faltan = _faltan(*herramientas)
    if faltan:
        print(f"  AVISO: faltan {', '.join(faltan)}; se conservan los PDFs previos.")
        return OMITIDO
    for cmd in cmds:
        if _correr(cmd) == FALLO:
            return FALLO
    return OK


def _latexmk(fuente: str, salida: str, xelatex: bool = False) -> list[str]:
    cmd = ["latexmk", "-pdf"]
    if xelatex:
        cmd.append("-xelatex")
    return [
        *cmd,
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-outdir={salida}",
        fuente,
    ]


def _modulo_disponible(nombre: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(nombre) is not None


def f1_informe(ctx: Contexto) -> str:
    return _latex(
        ctx,
        [_latexmk("reports/informe.tex", "build/reports", xelatex=True)],
        ("latexmk", "xelatex"),
    )


def f1_presentacion(ctx: Contexto) -> str:
    return _latex(
        ctx, [_latexmk("slides/presentacion.tex", "build/presentacion")], ("latexmk",)
    )


MUESTRA = RAIZ / "data/processed/pulsedb_muestra"
CATALOGO = RAIZ / "data/processed/pulsedb_catalogo"


def f2_verificacion(ctx: Contexto) -> str:
    if ctx.sin_pruebas:
        print("  (se omite: --sin-pruebas)", flush=True)
        return OMITIDO
    estado = OK
    if _modulo_disponible("ruff"):
        estado = _correr(_py("ruff", "check", "."))
    else:
        print("  AVISO: ruff no instalado (uv sync --locked lo instala); se omite.")
    if estado == OK:
        estado = _correr(_py("pytest", "-q"))
    return estado


def f2_catalogo(ctx: Contexto) -> str:
    info = ctx.pulsedb / "Info_Files" / "PulseDB_Info.mat"
    existe = (CATALOGO / "sujetos.csv").exists()
    if not info.exists():
        if existe:
            print(f"  AVISO: no está {info}; se reutiliza el catálogo existente.")
            return OMITIDO
        print(f"  ERROR: falta {info} y no hay catálogo previo.", flush=True)
        return FALLO
    if existe and not ctx.forzar:
        print("  Catálogo existente: se reutiliza (--forzar para rehacerlo).")
        print(
            "  Ojo: rehacerlo cambia los SUBJ-xxxxx y obliga a rehacer todo lo demás."
        )
        return OMITIDO
    return _correr(
        _py(
            "src.ingestion.pulsedb_catalog", "--info", str(info), "--out", str(CATALOGO)
        )
    )


def f2_muestra(ctx: Contexto) -> str:
    seg = ctx.pulsedb / "Segment_Files"
    hay_ondas = any(seg.glob("PulseDB_MIMIC/*.mat")) or any(
        seg.glob("PulseDB_Vital/*.mat")
    )
    previa = any(MUESTRA.glob("ventanas*.csv"))
    if not hay_ondas:
        if previa:
            print(
                f"  AVISO: no hay formas de onda en {seg} (¿Drive sin montar?); "
                "se reutiliza la muestra existente en data/processed/pulsedb_muestra."
            )
            return OMITIDO
        print(f"  ERROR: no hay formas de onda en {seg} ni muestra previa.", flush=True)
        return FALLO
    manifiesto = RAIZ / "data/processed/pulsedb_particion/manifiesto_patient_wise.json"
    if not manifiesto.exists():
        print(
            f"  ERROR: falta {manifiesto.relative_to(RAIZ)}; el plan de muestreo elige "
            "pacientes dentro de cada partición. Ejecute antes --pasos particiones.",
            flush=True,
        )
        return FALLO
    if previa and ctx.forzar:
        respaldo = MUESTRA.with_name(
            f"{MUESTRA.name}_anterior_{datetime.now(UTC).astimezone():%Y%m%d_%H%M%S}"
        )
        MUESTRA.rename(respaldo)
        print(f"  Muestra previa movida a {respaldo.relative_to(RAIZ)} (no se borra).")
    MUESTRA.mkdir(parents=True, exist_ok=True)
    base = _py(
        "src.ingestion.pulsedb_sample",
        "--raiz-pulsedb",
        str(ctx.pulsedb),
        "--n-por-fuente",
        str(ctx.n_por_fuente),
        "--k-ventanas",
        str(ctx.k_ventanas),
        "--semilla",
        str(ctx.semilla),
        "--tiempo-max",
        "1000000000",
        "--partes",
        str(ctx.partes),
    )
    print(f"  Lanzando {ctx.partes} proceso(s) en paralelo...", flush=True)
    procesos = [
        subprocess.Popen([*base, "--parte", str(i)], cwd=RAIZ)
        for i in range(ctx.partes)
    ]
    codigos = [p.wait() for p in procesos]
    if any(c == 2 for c in codigos):
        print("  La muestra previa es de una versión anterior: use --forzar.")
    if any(c == 4 for c in codigos):
        print("  Muestreo abortado por errores de E/S seguidos (¿cuota de Drive?).")
    return OK if all(c == 0 for c in codigos) else FALLO


def f2_particiones(ctx: Contexto) -> str:
    return _correr(
        _py("src.partitioning.partition_pulsedb", "--semilla", str(ctx.semilla))
    )


def f2_carpetas(ctx: Contexto) -> str:
    return _correr(_py("src.partitioning.organizar_splits"))


def f2_dqr(ctx: Contexto) -> str:
    return _correr(_py("src.reports.pulsedb_dqr_analysis"))


def f2_auditoria_compuerta(ctx: Contexto) -> str:
    if not any(MUESTRA.glob("ventanas*.csv")):
        print("  AVISO: no hay muestra en data/processed/pulsedb_muestra; se omite.")
        return OMITIDO
    if _correr(_py("src.sqi.auditar_compuerta")) == OK:
        return OK
    print("  AVISO: la auditoría de la compuerta falló; sus figuras quedan sin regenerar.")
    return OK_CON_AVISO


def f2_figuras_sinteticas(ctx: Contexto) -> str:
    return _correr(_py("src.reports.generate_visualizations", "--synthetic-demo"))


def f2_informes(ctx: Contexto) -> str:
    return _latex(
        ctx,
        [["bash", "scripts/fase2/construir_informes_fase2.sh"]],
        ("pandoc", "xelatex"),
    )


def f2_presentacion(ctx: Contexto) -> str:
    return _latex(
        ctx,
        [_latexmk("slides/presentacion_fase2.tex", "build/presentacion")],
        ("latexmk",),
    )


def f2_verificar_pat(ctx: Contexto) -> str:
    if _correr(_py("pytest", "-q", "tests/test_paso3_pat.py")) != OK:
        return FALLO
    if not any((RAIZ / "data/splits").glob("*/*/senales.npz")):
        print("  AVISO: no hay senales.npz en data/splits; solo se verificó con sintéticas.")
        return OK
    return _correr(
        _py(
            "src.features.verificacion_pat",
            "--min-fraccion",
            "0.90",
            "--out",
            "data/splits/auditoria_pat.json",
        )
    )


def f3_verificar_carpetas(ctx: Contexto) -> str:
    if not (RAIZ / "data/splits/train").is_dir():
        print("  No existen data/splits: ejecute antes --fase 2 --pasos carpetas.")
        return FALLO
    return _correr(_py("src.partitioning.organizar_splits", "--solo-verificar"))


def f3_abt(ctx: Contexto) -> str:
    muestra = next(iter(sorted((RAIZ / "data/splits/train").glob("*/ventanas.csv"))), None)
    encabezado = muestra.read_text(encoding="utf-8").split("\n", 1)[0] if muestra else ""
    if "feat_pat_pie_media_ms" not in encabezado and (
        RAIZ / "data/processed/pulsedb_abt/abt_v1.1.0.csv.gz"
    ).exists():
        return _correr(_py("src.modeling.regenerar_abt"))
    return _correr(_py("src.modeling.abt"))


def f3_modelado(ctx: Contexto) -> str:
    return _correr(
        _py(
            "src.modeling.run_fase3",
            "--semilla",
            str(ctx.semilla),
            "--solo",
            "1,2,3,4,5,6,7,8",
        )
    )


def f3_curvas(ctx: Contexto) -> str:
    return _correr(
        _py("src.modeling.run_fase3", "--semilla", str(ctx.semilla), "--solo", "9")
    )


def f3_cv(ctx: Contexto) -> str:
    return _correr(
        _py(
            "src.modeling.validacion_cruzada",
            "--semilla",
            str(ctx.semilla),
            "--pliegues",
            "10",
        )
    )


def f3_puerta_d3(ctx: Contexto) -> str:
    return _correr(
        _py("src.modeling.validacion_cruzada", "--puerta-d3", "--semilla", str(ctx.semilla))
    )


def f3_escalera(ctx: Contexto) -> str:
    return _correr(_py("src.modeling.escalera_modelos", "--semilla", str(ctx.semilla)))


def f3_calibrado(ctx: Contexto) -> str:
    return _correr(_py("src.modeling.modo_calibrado", "--semilla", str(ctx.semilla)))


def f3_calibrado_hta(ctx: Contexto) -> str:
    return _correr(_py("src.modeling.evaluacion_calibrado", "--split", "val"))


def f3_cierre(ctx: Contexto) -> str:
    if "cierre" not in ctx.pasos_pedidos:
        print("  AVISO: el cierre (R4) solo corre con --pasos cierre explícito; se omite.")
        return OMITIDO
    return _correr(_py("src.modeling.cierre_test", "--semilla", str(ctx.semilla)))


def f3_secuencias(ctx: Contexto) -> str:
    return _correr(_py("src.features.secuencias_latidos"))


def f3_hibrida(ctx: Contexto) -> str:
    if not _modulo_disponible("torch"):
        print("  AVISO: torch no está instalado (uv sync --locked); se omite.")
        return OMITIDO
    return _correr(_py("src.modeling.red_hibrida", "--semilla", str(ctx.semilla)))


def f3_informes(ctx: Contexto) -> str:
    return _latex(
        ctx, [["bash", "scripts/fase3/construir_informes_fase3.sh"]], ("latexmk",)
    )


OOF_F3 = RAIZ / "results/modeling/fase3_v2/predicciones_oof.csv"
TEST_F3 = RAIZ / "results/modeling/fase3/predicciones_test.csv"


def _requiere_oof() -> bool:
    if not OOF_F3.exists():
        print("  ERROR: corra antes --fase 3 --pasos escalera", flush=True)
        return False
    if not TEST_F3.exists():
        print("  AVISO: parte de test pendiente: corra --pasos cierre", flush=True)
    return True


def _f4(modulo: str, *extra: str) -> str:
    if not _requiere_oof():
        return FALLO
    return _correr(_py(modulo, *extra))


def f4_reporte_exp(ctx: Contexto) -> str:
    return _f4("src.evaluation.reporte_experimentos")


def f4_curvas(ctx: Contexto) -> str:
    return _f4("src.evaluation.curvas")


def f4_validez_tec(ctx: Contexto) -> str:
    return _f4("src.evaluation.validez_tecnica")


def f4_validez_clin(ctx: Contexto) -> str:
    return _f4("src.evaluation.validez_clinica")


CODIGO_SIN_MODELO_APROBADO = CODIGO_OMITIDO


def _correr_con_omitido(modulo: str, *args: str, aviso_omitido: str = "") -> str:
    cmd = _py(modulo, *args)
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, cwd=RAIZ, check=False)
    if r.returncode == CODIGO_OMITIDO:
        print(f"  {aviso_omitido or 'No aplica: el paso se omite (código 3).'}", flush=True)
        return OMITIDO
    if r.returncode == CODIGO_ALERTA:
        print("  \033[31mALERTA: el paso dejó alertas (código 4); revise el resumen.\033[0m", flush=True)
        return OK_CON_AVISO
    return OK if r.returncode == 0 else FALLO


def f4_empaquetar(ctx: Contexto) -> str:
    if not _requiere_oof():
        return FALLO
    return _correr_con_omitido(
        "src.serving.empaquetar",
        aviso_omitido="Sin modelo aprobado: no se empaqueta; la Fase 4 sigue (no-go documentado).",
    )


def f4_explicabilidad(ctx: Contexto) -> str:
    return _f4("src.evaluation.explicabilidad")


def f4_riesgos(ctx: Contexto) -> str:
    return _f4("src.evaluation.riesgos")


def f4_informe(ctx: Contexto) -> str:
    if _f4("src.evaluation.tablas_latex") == FALLO:
        return FALLO
    return _latex(
        ctx, [["bash", "scripts/fase4/construir_informes_fase4.sh"]], ("latexmk",)
    )


RESUMEN_F4 = RAIZ / "results/evaluation/fase4/resumen_fase4.json"
_SIN_FIRMA = "Sin decisión firmada >= GO_CONDICIONAL: la Parte B se omite."


def _requiere_resumen_f4() -> bool:
    if not RESUMEN_F4.exists():
        print("  ERROR: corra antes --fase 4", flush=True)
        return False
    return True


def f5_estratificacion(ctx: Contexto) -> str:
    if not _requiere_resumen_f4():
        return FALLO
    return _correr_con_omitido("src.fase5.estratificacion")


def f5_clasificacion(ctx: Contexto) -> str:
    if not _requiere_resumen_f4():
        return FALLO
    return _correr_con_omitido("src.fase5.clasificacion")


def f5_go_no_go(ctx: Contexto) -> str:
    return _correr_con_omitido("src.fase5.go_no_go")


def f5_mitigacion(ctx: Contexto) -> str:
    return _correr_con_omitido("src.fase5.mitigacion")


def f5_linaje(ctx: Contexto) -> str:
    return _correr_con_omitido("src.mlops.linaje")


def f5_registro(ctx: Contexto) -> str:
    return _correr_con_omitido("src.mlops.registro_modelos", aviso_omitido=_SIN_FIRMA)


def f5_simulacion(ctx: Contexto) -> str:
    return _correr_con_omitido("src.serving.simulador_flujo", "--en-proceso", aviso_omitido=_SIN_FIRMA)


def f5_monitoreo(ctx: Contexto) -> str:
    return _correr_con_omitido("src.mlops.monitoreo", "--simulacion", aviso_omitido=_SIN_FIRMA)


def f5_mantenimiento(ctx: Contexto) -> str:
    return _correr_con_omitido("src.mlops.reentrenamiento", aviso_omitido=_SIN_FIRMA)


def f5_imagenes_globales(ctx: Contexto) -> str:
    return _correr(_py("src.reports.imagenes_globales"))


def f5_informe(ctx: Contexto) -> str:
    if _correr_con_omitido("src.fase5.tablas_latex_f5") == FALLO:
        return FALLO
    return _latex(
        ctx, [["bash", "scripts/fase5/construir_informes_fase5.sh"]], ("latexmk",)
    )


PASOS: tuple[Paso, ...] = (
    Paso(1, "informe", "Informe de la Fase 1 (LaTeX)", f1_informe),
    Paso(1, "presentacion", "Presentación de la Fase 1 (Beamer)", f1_presentacion),
    Paso(2, "verificacion", "ruff + pytest", f2_verificacion),
    Paso(2, "catalogo", "Catálogo de metadatos y etiquetas", f2_catalogo),
    Paso(2, "particiones", "Partición patient-wise y certificado", f2_particiones),
    Paso(
        2,
        "muestra",
        "Muestra ECG + PPG por partición y estrato de PAS",
        f2_muestra,
    ),
    Paso(2, "carpetas", "Carpetas train/val/test por paciente", f2_carpetas),
    Paso(2, "dqr", "Estadísticas y figuras del DQR", f2_dqr),
    Paso(
        2,
        "auditoria_compuerta",
        "Figuras de la auditoría de la compuerta de calidad",
        f2_auditoria_compuerta,
    ),
    Paso(
        2,
        "figuras_sinteticas",
        "Figuras de verificación sintética",
        f2_figuras_sinteticas,
    ),
    Paso(
        2,
        "verificar_pat",
        "Paso 3: verificación del PAT y compensación de filtros",
        f2_verificar_pat,
    ),
    Paso(2, "informes", "PDFs de los informes de la Fase 2", f2_informes),
    Paso(2, "presentacion", "Presentación de la Fase 2", f2_presentacion),
    Paso(
        3,
        "verificar_carpetas",
        "Re-verifica el aislamiento de las carpetas",
        f3_verificar_carpetas,
    ),
    Paso(3, "abt", "Tabla analítica (ABT) desde las carpetas", f3_abt),
    Paso(
        3,
        "modelado",
        "Bloques 1-8: baselines, avanzados, tuning, clasificación",
        f3_modelado,
    ),
    Paso(
        3, "curvas", "Bloque 9: curvas por época y aprendizaje vs validación", f3_curvas
    ),
    Paso(3, "cv", "Bloque 10: CV de 10 pliegues por paciente (AUC, F1, ROC)", f3_cv),
    Paso(
        3,
        "secuencias",
        "Secuencias de latidos y señal para la red híbrida",
        f3_secuencias,
    ),
    Paso(
        3, "hibrida", "Bloque 11: red híbrida LSTM‖CNN (65/20/15, curvas)", f3_hibrida
    ),
    Paso(3, "puerta_d3", "Paso 6: puerta D3 (PAS barajada entre pacientes)", f3_puerta_d3),
    Paso(3, "escalera", "Paso 7: escalera de modelos y selección", f3_escalera),
    Paso(3, "calibrado", "Paso 8: modo calibrado (Delta-PAS)", f3_calibrado),
    Paso(
        3,
        "calibrado_hta",
        "Paso 8b: AUC/F1 de HTA del modo calibrado y figuras definitivas",
        f3_calibrado_hta,
    ),
    Paso(3, "cierre", "Paso 9: evaluación única del test congelado (R4)", f3_cierre),
    Paso(3, "informes", "Informe y presentación de la Fase 3", f3_informes),
    Paso(4, "reporte_exp", "4.1 Reporte de experimentos y reproducibilidad", f4_reporte_exp),
    Paso(4, "curvas", "4.2 ROC/PR, aprendizaje, calibración, importancia", f4_curvas),
    Paso(
        4, "validez_tec", "4.4 Desempeño, incertidumbre (conformal), estabilidad", f4_validez_tec
    ),
    Paso(4, "validez_clin", "4.5 Umbrales, curva de decisión, costos", f4_validez_clin),
    Paso(4, "empaquetar", "4.3 Artefacto + esquemas + model card", f4_empaquetar),
    Paso(4, "explicabilidad", "4.6 Errores críticos y equidad", f4_explicabilidad),
    Paso(4, "riesgos", "4.7 Seguridad, privacidad, robustez, dominio", f4_riesgos),
    Paso(4, "informe", "Informe y presentación de la Fase 4", f4_informe),
    Paso(5, "estratificacion", "5.1 Evaluación estratificada por subpoblaciones", f5_estratificacion),
    Paso(5, "clasificacion", "5.2 Matrices de confusión, ROC/PR por estrato, lift/gain", f5_clasificacion),
    Paso(5, "go_no_go", "5.3 Propuesta go/no-go y verificación de firma", f5_go_no_go),
    Paso(5, "mitigacion", "5.4 Plan de mitigación y restricciones de uso", f5_mitigacion),
    Paso(5, "linaje", "5.7 Linaje de datos y modelo", f5_linaje),
    Paso(5, "registro", "5.7 Registro de modelos: candidato -> sandbox", f5_registro),
    Paso(5, "simulacion", "5.6 Replay en sandbox (modo sombra) + escenarios", f5_simulacion),
    Paso(5, "monitoreo", "5.8 Drift, desempeño y alertas", f5_monitoreo),
    Paso(5, "mantenimiento", "5.9 Disparadores de reentrenamiento y auditoría", f5_mantenimiento),
    Paso(
        5,
        "imagenes_globales",
        "Todas las imágenes del proyecto en results/imagenes_globales",
        f5_imagenes_globales,
    ),
    Paso(5, "informe", "Informe y presentación de la Fase 5", f5_informe),
)


def planificar(fases: list[int], pasos: set[str] | None) -> list[Paso]:
    validas = sorted({p.fase for p in PASOS})
    malas = [f for f in fases if f not in validas]
    if malas:
        raise ValueError(f"Fase(s) inexistente(s): {malas}; válidas: {validas}")
    seleccion = [p for f in sorted(set(fases)) for p in PASOS if p.fase == f]
    if pasos:
        conocidos = {p.nombre for p in seleccion}
        desconocidos = sorted(pasos - conocidos)
        if desconocidos:
            raise ValueError(
                f"Paso(s) {desconocidos} no existen en la(s) fase(s) {sorted(set(fases))}. "
                f"Disponibles: {sorted(conocidos)}"
            )
        seleccion = [p for p in seleccion if p.nombre in pasos]
    return seleccion


def listar() -> str:
    lineas = []
    for f in sorted({p.fase for p in PASOS}):
        lineas.append(f"Fase {f}:")
        lineas += [f"  {p.nombre:20s} {p.descripcion}" for p in PASOS if p.fase == f]
    return "\n".join(lineas)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Ejecuta solo las fases/pasos indicados del proyecto AASIM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=listar(),
    )
    ap.add_argument("--fase", type=int, nargs="+", help="fase(s) a ejecutar: 1 2 3 4 5")
    ap.add_argument("--pasos", type=str, default="", help="lista separada por comas")
    ap.add_argument("--listar", action="store_true", help="muestra fases y pasos")
    ap.add_argument(
        "--pulsedb", type=Path, default=RAIZ / "data/raw/datos_drive/PulseDB_v2_0"
    )
    ap.add_argument("--n-por-fuente", type=int, default=250)
    ap.add_argument("--k-ventanas", type=int, default=20)
    ap.add_argument("--partes", type=int, default=2)
    ap.add_argument("--semilla", type=int, default=20260920)
    ap.add_argument("--forzar", action="store_true", help="rehace catálogo/muestra")
    ap.add_argument("--sin-latex", action="store_true", help="omite PDFs")
    ap.add_argument("--sin-pruebas", action="store_true", help="omite ruff + pytest")
    ap.add_argument(
        "--continuar", action="store_true", help="sigue aunque falle un paso"
    )
    args = ap.parse_args(argv)

    if args.listar or not args.fase:
        print(listar())
        if not args.fase and not args.listar:
            print("\nIndique --fase (p. ej. --fase 2).")
            return 2
        return 0

    pasos = {p.strip() for p in args.pasos.split(",") if p.strip()} or None
    try:
        plan = planificar(args.fase, pasos)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2

    ctx = Contexto(
        pulsedb=args.pulsedb,
        n_por_fuente=args.n_por_fuente,
        k_ventanas=args.k_ventanas,
        partes=args.partes,
        semilla=args.semilla,
        forzar=args.forzar,
        sin_latex=args.sin_latex,
        sin_pruebas=args.sin_pruebas,
        pasos_pedidos=frozenset(pasos or ()),
    )
    resultados: list[tuple[Paso, str, float]] = []
    t_total = time.time()
    for i, paso in enumerate(plan, 1):
        print(
            f"\n== [{i}/{len(plan)}] Fase {paso.fase} · {paso.nombre}: {paso.descripcion} ==",
            flush=True,
        )
        t0 = time.time()
        estado = paso.accion(ctx)
        resultados.append((paso, estado, time.time() - t0))
        if estado == FALLO and not args.continuar:
            print(f"\nSe detiene: falló «{paso.nombre}» (use --continuar para seguir).")
            break

    print("\n== Resumen ==")
    for paso, estado, dt in resultados:
        print(f"  Fase {paso.fase} {paso.nombre:20s} {estado:8s} {dt:7.1f} s")
    no_corridos = plan[len(resultados) :]
    for paso in no_corridos:
        print(f"  Fase {paso.fase} {paso.nombre:20s} {'no corrido':8s}")
    print(f"  Total {time.time() - t_total:.1f} s")
    return 1 if any(e == FALLO for _, e, _ in resultados) else 0


if __name__ == "__main__":
    sys.exit(main())
