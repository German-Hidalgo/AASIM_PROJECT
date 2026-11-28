from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

from src.evaluation.config_fase4 import ConfigFase4
from src.modeling.config import _ROOT
from src.modeling.tracking import guardar_registro, nuevo_registro

PAQUETES_ENTORNO: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "torch",
    "jsonschema",
)


def hash_codigo(raiz: Path = _ROOT / "src") -> str:
    raiz = Path(raiz)
    h = hashlib.sha256()
    for f in sorted(raiz.rglob("*.py")):
        if "Pruebas_jupyter" in f.parts or "__pycache__" in f.parts:
            continue
        h.update(str(f.relative_to(raiz).as_posix()).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _instalado(paquete: str) -> bool:
    from importlib.metadata import PackageNotFoundError, version

    try:
        version(paquete)
    except PackageNotFoundError:
        return False
    return True


def _git(*args: str) -> str:
    try:
        r = subprocess.run(
            ["git", *args], capture_output=True, text=True, cwd=_ROOT, check=False
        )
    except OSError:
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def versiones_entorno() -> dict[str, str]:
    from importlib.metadata import version

    v = {p: version(p) for p in PAQUETES_ENTORNO if _instalado(p)}
    v["python"] = platform.python_version()
    v["sistema"] = platform.platform()
    v["git_commit"] = _git("rev-parse", "HEAD")
    v["git_sucio"] = str(bool(_git("status", "--porcelain")))
    return v


def _version_abt(cfg: ConfigFase4) -> str:
    man = cfg.fase3.abt_dir / "abt_manifest.json"
    if not man.exists():
        return "desconocida"
    try:
        return str(json.loads(man.read_text(encoding="utf-8")).get("version", "desconocida"))
    except (OSError, ValueError):
        return "desconocida"


def _solo_escalares(metricas: dict[str, Any], prefijo: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in metricas.items():
        clave = f"{prefijo}{k}"
        if isinstance(v, dict):
            out.update(_solo_escalares(v, clave + "."))
        elif isinstance(v, bool):
            out[clave] = float(v)
        elif isinstance(v, int | float) and v == v:
            out[clave] = float(v)
    return out


def _ruta_relativa(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(_ROOT))
    except ValueError:
        return str(p)


def registrar_paso(
    cfg: ConfigFase4,
    paso: str,
    metricas: dict[str, Any],
    params: dict[str, Any],
    artefactos: list[Path],
    hash_datos: str = "",
    fase: int = 4,
) -> Path:
    reg = nuevo_registro(
        version_abt=_version_abt(cfg),
        semilla=cfg.semilla,
        tarea="evaluacion",
        params=params,
        metricas=_solo_escalares(metricas),
        hash_codigo=hash_codigo(),
        fase=fase,
        paso=paso,
        hash_datos=hash_datos,
        entorno=versiones_entorno(),
        artefactos={
            _ruta_relativa(p): sha256_archivo(p) for p in artefactos if Path(p).is_file()
        },
    )
    return guardar_registro(reg, cfg.fase3.log_dir)
