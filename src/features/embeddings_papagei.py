from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from src.features.recalculo_pat import ruta_npz

REPO_PAPAGEI = Path(
    os.environ.get(
        "AASIM_PAPAGEI_DIR", Path.home() / "AASIM_local" / "papagei-foundation-model"
    )
)
PESOS = REPO_PAPAGEI / "weights" / "papagei_s.pt"
CONFIG_MODELO: dict[str, int] = {
    "base_filters": 32,
    "kernel_size": 3,
    "stride": 2,
    "groups": 1,
    "n_block": 18,
    "n_classes": 512,
    "n_experts": 3,
}
FS = 125.0
N_MUESTRAS = 1250
DIR_SALIDA = Path("data/processed/papagei")

PARAMS_FILTRO: dict[str, Any] = {
    "zscore": {"eps": 1e-7, "ddof": 0, "dtype": "float32"},
    "cheby2": {"orden": 4, "rs_db": 20, "banda_hz": [0.5, 12.0], "tipo": "bandpass",
               "aplicacion": "filtfilt"},
    "media_movil": {"ventana_ms": 50, "aplicacion": "filtfilt"},
    "fuente": "example_papagei.ipynb -> torch_ecg Normalize + pyPPG.preproc.Preprocess",
}


def preprocesar(ppg: np.ndarray, fs: float = FS) -> np.ndarray:
    x = np.asarray(ppg)
    forma = x.shape
    x2 = np.atleast_2d(x).astype(np.float32)
    if not np.all(np.isfinite(x2)):
        raise ValueError("PPG con valores no finitos: no se puede preprocesar.")
    p = PARAMS_FILTRO
    media = np.mean(x2, axis=1, keepdims=True, dtype=np.float32)
    de = np.std(x2, axis=1, keepdims=True, dtype=np.float32)
    z = ((x2 - media) / (de + np.float32(p["zscore"]["eps"]))).astype(np.float32)
    b, a = signal.cheby2(
        p["cheby2"]["orden"], p["cheby2"]["rs_db"], p["cheby2"]["banda_hz"], "bandpass", fs=fs
    )
    y = signal.filtfilt(b, a, z, axis=1)
    win = round(fs * p["media_movil"]["ventana_ms"] / 1000)
    y = signal.filtfilt(np.ones(win) / win, 1, y, axis=1)
    return y.astype(np.float32).reshape(forma)


def cargar_modelo(repo: Path = REPO_PAPAGEI, pesos: Path = PESOS, dispositivo: str = "cpu"):
    import torch

    repo, pesos = Path(repo), Path(pesos)
    if not (repo / "models" / "resnet.py").exists():
        raise FileNotFoundError(
            f"No se encontró el repo de PaPaGei en {repo} (falta models/resnet.py). "
            "Clónelo en ~/AASIM_local o indique la ruta con AASIM_PAPAGEI_DIR."
        )
    if not pesos.exists():
        raise FileNotFoundError(f"No se encontraron los pesos de PaPaGei-S en {pesos}.")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from models.resnet import ResNet1DMoE

    modelo = ResNet1DMoE(in_channels=1, **CONFIG_MODELO)
    estado = torch.load(pesos, map_location="cpu", weights_only=True)
    estado = {(k[7:] if k.startswith("module.") else k): v for k, v in estado.items()}
    modelo.load_state_dict(estado, strict=True)
    return modelo.to(dispositivo).eval()


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _commit(repo: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def embeddings_paciente(
    modelo: Any, sid: str, ventanas: list[int], dispositivo: str, lote: int
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    ruta = ruta_npz(sid)
    if ruta is None:
        raise FileNotFoundError(f"No hay .npz de señales para {sid}.")
    with np.load(ruta, allow_pickle=False) as z:
        fs = float(z["fs"]) if "fs" in z.files else float("nan")
        ppg = z["ppg"]
        win = z["win_index"].astype(np.int64)
    if fs != FS or ppg.shape[1] != N_MUESTRAS:
        raise ValueError(f"{sid}: fs = {fs} y {ppg.shape[1]} muestras (se esperan 125 Hz y 1250).")
    pedidas = set(int(w) for w in ventanas)
    sel = np.array([int(w) in pedidas for w in win])
    win_sel = win[sel]
    x = preprocesar(ppg[sel])
    salidas = []
    with torch.inference_mode():
        for i in range(0, len(x), lote):
            t = torch.from_numpy(x[i : i + lote][:, None, :]).to(dispositivo)
            salidas.append(modelo(t)[0].float().cpu().numpy())
    emb = np.concatenate(salidas, axis=0) if salidas else np.empty((0, 512), np.float32)
    return win_sel, emb.astype(np.float32)


def extraer(
    dispositivo: str = "cpu",
    hilos: int = 2,
    lote: int = 32,
    max_pacientes: int | None = None,
    solo_prueba: bool = False,
    dir_salida: Path = DIR_SALIDA,
) -> dict[str, Any]:
    import torch

    from src.modeling.abt import cargar_abt
    from src.modeling.config import ConfigFase3

    torch.set_num_threads(max(1, int(hilos)))
    if dispositivo == "auto":
        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    abt = cargar_abt(ConfigFase3().abt_dir)[["subject_id", "win_index"]]
    abt = abt.assign(subject_id=abt["subject_id"].astype(str))
    grupos = {s: g["win_index"].astype(int).tolist() for s, g in abt.groupby("subject_id")}
    sujetos = sorted(grupos)
    if max_pacientes:
        sujetos = sujetos[:max_pacientes]

    cache = Path(dir_salida) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    modelo = cargar_modelo(dispositivo=dispositivo)
    t_total, n_nuevas = 0.0, 0
    for i, sid in enumerate(sujetos, start=1):
        destino = cache / f"{sid}.npz"
        if destino.exists():
            continue
        t0 = time.perf_counter()
        win, emb = embeddings_paciente(modelo, sid, grupos[sid], dispositivo, lote)
        t_total += time.perf_counter() - t0
        n_nuevas += len(win)
        tmp = destino.with_suffix(".tmp.npz")
        np.savez(tmp, win_index=win.astype(np.int64), emb=emb.astype(np.float32))
        tmp.replace(destino)
        if solo_prueba:
            print(f"[papagei] {sid}: ventanas {len(win)} · emb {emb.shape} {emb.dtype}", flush=True)
        if i % 25 == 0:
            print(f"[papagei] {i}/{len(sujetos)} pacientes", flush=True)
    seg_ventana = t_total / n_nuevas if n_nuevas else float("nan")
    info: dict[str, Any] = {
        "dispositivo": dispositivo,
        "hilos": hilos,
        "ventanas_nuevas": n_nuevas,
        "segundos_por_ventana": seg_ventana,
    }
    if solo_prueba:
        print(f"[papagei] tiempo por ventana: {seg_ventana:.4f} s "
              f"(estimado para {len(abt)} ventanas: {seg_ventana * len(abt) / 60:.1f} min)")
        return info

    partes_s, partes_w, partes_e = [], [], []
    faltan: list[tuple[str, int]] = []
    for sid in sorted(grupos):
        destino = cache / f"{sid}.npz"
        if not destino.exists():
            faltan += [(sid, w) for w in grupos[sid]]
            continue
        with np.load(destino, allow_pickle=False) as z:
            win, emb = z["win_index"].astype(np.int64), z["emb"].astype(np.float32)
        presentes = set(win.tolist())
        faltan += [(sid, w) for w in grupos[sid] if w not in presentes]
        partes_s.append(np.full(len(win), sid))
        partes_w.append(win)
        partes_e.append(emb)
    manifiesto = {
        "commit_repo": _commit(REPO_PAPAGEI),
        "sha256_pesos": _sha256(PESOS),
        "config_modelo": CONFIG_MODELO,
        "parametros_filtro": PARAMS_FILTRO,
        "n_ventanas": int(sum(len(w) for w in partes_w)),
        "n_pacientes": len(partes_w),
        "fecha": datetime.now(UTC).isoformat(),
        "dispositivo": dispositivo,
        "ventanas_abt_sin_embedding": [[s, int(w)] for s, w in faltan],
    }
    (Path(dir_salida) / "manifest.json").write_text(
        json.dumps(manifiesto, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if faltan:
        raise RuntimeError(f"{len(faltan)} ventana(s) de la ABT sin embedding: {faltan[:20]}")
    np.savez(
        Path(dir_salida) / "embeddings_papagei_s.npz",
        subject_id=np.concatenate(partes_s).astype(str),
        win_index=np.concatenate(partes_w).astype(np.int64),
        emb=np.concatenate(partes_e).astype(np.float32),
    )
    info.update({k: manifiesto[k] for k in ("n_ventanas", "n_pacientes")})
    return info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Embeddings PaPaGei-S por ventana (experimento).")
    p.add_argument("--dispositivo", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--hilos", type=int, default=2)
    p.add_argument("--lote", type=int, default=32)
    p.add_argument("--max-pacientes", type=int, default=None)
    p.add_argument("--solo-prueba", action="store_true",
                   help="procesa --max-pacientes, imprime formas y tiempos y NO consolida")
    args = p.parse_args(argv)
    info = extraer(args.dispositivo, args.hilos, args.lote, args.max_pacientes, args.solo_prueba)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
