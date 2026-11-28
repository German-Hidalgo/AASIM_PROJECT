from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.secuencias_latidos import CARACTERISTICAS_LATIDO, cargar_particion
from src.modeling.config import SEMILLA_DEFAULT, ConfigFase3
from src.modeling.validacion_cruzada import mae_por_paciente, pesos_por_paciente

_IDX_PAT = CARACTERISTICAS_LATIDO.index("pat_pico_ms")


@dataclass(frozen=True)
class ConfigHibrida:
    oculto_lstm: int = 32
    capas_lstm: int = 2
    canales_conv: tuple[int, ...] = (16, 32, 32, 64)
    dim_fusion: int = 32
    dropout: float = 0.25
    peso_latidos: float = 0.3
    epocas: int = 150
    paciencia: int = 20
    criterio_paciencia: str = "auc"
    umbral_hipertension: float = 140.0
    registrar_capas: bool = True
    lote: int = 64
    lr: float = 1e-3
    peso_decay: float = 1e-3
    semilla: int = SEMILLA_DEFAULT


_ESCALERA: tuple[tuple[int, int, tuple[int, ...], int], ...] = (
    (4, 1, (4,), 4),
    (8, 1, (8, 8), 8),
    (16, 1, (8, 16), 16),
    (24, 2, (16, 32, 32), 24),
    (32, 2, (16, 32, 32, 64), 32),
)


def contar_parametros(cfg: ConfigHibrida, n_feat: int = 6) -> int:
    def _lstm(inp: int, hid: int) -> int:
        return 4 * ((inp + hid) * hid + 2 * hid)

    total = _lstm(n_feat, cfg.oculto_lstm)
    total += (cfg.capas_lstm - 1) * _lstm(cfg.oculto_lstm, cfg.oculto_lstm)
    total += 2 * cfg.oculto_lstm + (cfg.oculto_lstm + 1)
    entrada = 2
    for i, canales in enumerate(cfg.canales_conv):
        total += entrada * canales * (7 if i == 0 else 3) + canales + 2 * canales
        entrada = canales
    dim = cfg.oculto_lstm + cfg.canales_conv[-1]
    total += 2 * dim + (dim * cfg.dim_fusion + cfg.dim_fusion) + (cfg.dim_fusion + 1)
    return int(total)


def dimensionar_para(
    n_pacientes_train: int,
    base: ConfigHibrida | None = None,
    presupuesto_por_paciente: float = 50.0,
    n_feat: int = 6,
) -> ConfigHibrida:
    from dataclasses import replace

    base = base or ConfigHibrida()
    techo = presupuesto_por_paciente * max(n_pacientes_train, 1)
    elegida = None
    for oculto, capas, conv, fusion in _ESCALERA:
        cand = replace(
            base,
            oculto_lstm=oculto,
            capas_lstm=capas,
            canales_conv=conv,
            dim_fusion=fusion,
        )
        if contar_parametros(cand, n_feat) <= techo:
            elegida = cand
    if elegida is None:
        oculto, capas, conv, fusion = _ESCALERA[0]
        elegida = replace(
            base,
            oculto_lstm=oculto,
            capas_lstm=capas,
            canales_conv=conv,
            dim_fusion=fusion,
        )
    return elegida


def estadisticos_entrenamiento(datos: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    x, m = datos["x_latidos"], datos["mascara"] > 0
    valid = np.where(m[:, :, None], x, np.nan)
    mediana = np.nanmedian(valid, axis=(0, 1))
    mediana = np.where(np.isfinite(mediana), mediana, 0.0)
    rell = np.where(np.isfinite(valid), valid, mediana)
    media = rell[m].mean(axis=0)
    de = rell[m].std(axis=0)
    sig = datos["x_senal"].astype(np.float64)
    return {
        "mediana_latido": mediana,
        "media_latido": media,
        "de_latido": np.where(de > 1e-9, de, 1.0),
        "media_senal": sig.mean(axis=(0, 2)),
        "de_senal": np.maximum(sig.std(axis=(0, 2)), 1e-9),
        "media_y": np.array([float(datos["y_sbp"].mean())]),
        "de_y": np.array([max(float(datos["y_sbp"].std()), 1e-9)]),
    }


def preparar_entradas(
    datos: dict[str, np.ndarray], est: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, m = datos["x_latidos"].astype(np.float64), datos["mascara"].astype(np.float32)
    bandera_pat = np.isfinite(x[:, :, _IDX_PAT]).astype(np.float64)
    x = np.where(np.isfinite(x), x, est["mediana_latido"])
    x = (x - est["media_latido"]) / est["de_latido"]
    x = np.concatenate([x, bandera_pat[:, :, None]], axis=2)
    x *= m[:, :, None]
    sig = (datos["x_senal"] - est["media_senal"][None, :, None]) / est["de_senal"][
        None, :, None
    ]
    return x.astype(np.float32), m, sig.astype(np.float32)


def _auc_hipertension(
    y_mmhg: np.ndarray, pred_mmhg: np.ndarray, umbral: float
) -> float:
    from sklearn.metrics import roc_auc_score

    etiqueta = (np.asarray(y_mmhg) >= umbral).astype(int)
    if len(np.unique(etiqueta)) < 2:
        return float("nan")
    return float(roc_auc_score(etiqueta, np.asarray(pred_mmhg)))


def _criterio_paciencia(nombre: str) -> tuple[str, float]:
    tabla = {
        "auc": ("auc_val", -1.0),
        "mae_paciente": ("mae_val_por_paciente", 1.0),
        "perdida": ("perdida_val", 1.0),
    }
    if nombre not in tabla:
        raise ValueError(
            f"criterio_paciencia debe ser uno de {sorted(tabla)}, no {nombre!r}"
        )
    return tabla[nombre]


def repartir_pacientes_65(
    sujetos: np.ndarray,
    y_sbp: np.ndarray,
    semilla: int,
    fracciones: tuple[float, float] = (0.65, 0.20),
) -> dict[str, np.ndarray]:
    sujetos = np.asarray(sujetos, dtype=str)
    rng = np.random.default_rng(semilla)
    marcas: dict[str, str] = {}
    for clase in (0, 1):
        del_grupo = sorted(
            {
                s
                for s in set(sujetos)
                if int(np.median(y_sbp[sujetos == s]) >= 140.0) == clase
            }
        )
        rng.shuffle(del_grupo)
        n = len(del_grupo)
        n_tr = max(1, round(fracciones[0] * n)) if n else 0
        n_va = max(1, round(fracciones[1] * n)) if n > 2 else 0
        for i, s in enumerate(del_grupo):
            marcas[s] = (
                "entrena" if i < n_tr else ("valida" if i < n_tr + n_va else "prueba")
            )
    por_fila = np.array([marcas[s] for s in sujetos])
    return {parte: por_fila == parte for parte in ("entrena", "valida", "prueba")}


def _construir_modulos(cfg: ConfigHibrida, n_feat: int, largo_senal: int):
    import torch
    from torch import nn

    class RamaLstm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                n_feat,
                cfg.oculto_lstm,
                num_layers=cfg.capas_lstm,
                batch_first=True,
                dropout=cfg.dropout if cfg.capas_lstm > 1 else 0.0,
            )
            self.norma = nn.LayerNorm(cfg.oculto_lstm)
            self.drop = nn.Dropout(cfg.dropout)
            self.cabeza_latido = nn.Linear(cfg.oculto_lstm, 1)

        def forward(self, x, mascara):
            h, _ = self.lstm(x)
            h = self.drop(self.norma(h))
            por_latido = self.cabeza_latido(h).squeeze(-1)
            m = mascara.unsqueeze(-1)
            resumen = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
            return resumen, por_latido

    class RamaConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            bloques: list[nn.Module] = []
            entrada = 2
            for i, canales in enumerate(cfg.canales_conv):
                bloques += [
                    nn.Conv1d(
                        entrada,
                        canales,
                        kernel_size=7 if i == 0 else 3,
                        stride=2,
                        padding=3 if i == 0 else 1,
                    ),
                    nn.BatchNorm1d(canales),
                    nn.ReLU(),
                ]
                entrada = canales
            self.bloques = nn.Sequential(*bloques)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.drop = nn.Dropout(cfg.dropout)

        def forward(self, senal):
            z = self.bloques(senal)
            return self.drop(self.pool(z).squeeze(-1))

    class Hibrida(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = RamaLstm()
            self.conv = RamaConv()
            dim = cfg.oculto_lstm + cfg.canales_conv[-1]
            self.fusion = nn.Sequential(
                nn.BatchNorm1d(dim),
                nn.Dropout(cfg.dropout),
                nn.Linear(dim, cfg.dim_fusion),
                nn.ReLU(),
                nn.Linear(cfg.dim_fusion, 1),
            )

        def forward(self, x_lat, mascara, senal):
            resumen, por_latido = self.lstm(x_lat, mascara)
            emb_conv = self.conv(senal)
            fusionado = torch.cat([resumen, emb_conv], dim=1)
            return self.fusion(fusionado).squeeze(-1), por_latido

    torch.manual_seed(cfg.semilla)
    _ = largo_senal
    return Hibrida()


class RedHibrida:
    def __init__(self, cfg: ConfigHibrida | None = None) -> None:
        self.cfg = cfg or ConfigHibrida()
        self.historial_: list[dict[str, float]] = []
        self.historial_capas_: list[dict[str, Any]] = []
        self.diagnostico_capas_: dict[str, Any] = {}
        self.mejor_epoca_: int | None = None
        self._est: dict[str, np.ndarray] | None = None

    def _dispositivo(self) -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def fit(
        self,
        train: dict[str, np.ndarray],
        val: dict[str, np.ndarray],
        prueba: dict[str, np.ndarray] | None = None,
        verbose_cada: int = 10,
    ) -> RedHibrida:
        import copy

        import torch

        cfg = self.cfg
        dev = self._dispositivo()
        self._est = estadisticos_entrenamiento(train)
        xs, ms, gs = {}, {}, {}
        ys, ws = {}, {}
        conjuntos = {"train": train, "val": val} | (
            {"prueba": prueba} if prueba else {}
        )
        for nombre, d in conjuntos.items():
            x, m, s = preparar_entradas(d, self._est)
            xs[nombre] = (
                torch.tensor(x, device=dev),
                torch.tensor(m, device=dev),
                torch.tensor(s, device=dev),
            )
            ys[nombre] = torch.tensor(
                (d["y_sbp"] - self._est["media_y"][0]) / self._est["de_y"][0],
                dtype=torch.float32,
                device=dev,
            )
            gs[nombre] = d["sujeto"].astype(str)
            ws[nombre] = torch.tensor(
                pesos_por_paciente(gs[nombre]), dtype=torch.float32, device=dev
            )
            ms[nombre] = xs[nombre][1]

        modelo = _construir_modulos(
            cfg, n_feat=xs["train"][0].shape[2], largo_senal=xs["train"][2].shape[2]
        ).to(dev)
        opt = torch.optim.Adam(
            modelo.parameters(), lr=cfg.lr, weight_decay=cfg.peso_decay
        )

        def perdida_lote(idx) -> Any:
            x, m, s = (t[idx] for t in xs["train"])
            y, w = ys["train"][idx], ws["train"][idx]
            pred, por_latido = modelo(x, m, s)
            p_ventana = (w * (pred - y) ** 2).sum() / w.sum()
            err_lat = (por_latido - y.unsqueeze(1)) ** 2 * m
            p_latidos = (w * (err_lat.sum(1) / m.sum(1).clamp(min=1.0))).sum() / w.sum()
            return p_ventana + cfg.peso_latidos * p_latidos

        @torch.no_grad()
        def evaluar(nombre: str) -> dict[str, float]:
            modelo.eval()
            x, m, s = xs[nombre]
            pred, _ = modelo(x, m, s)
            err = pred - ys[nombre]
            mmhg = float(self._est["de_y"][0])
            pred_mmhg = pred.cpu().numpy() * mmhg + float(self._est["media_y"][0])
            y_mmhg = ys[nombre].cpu().numpy() * mmhg + float(self._est["media_y"][0])
            salida = {
                f"perdida_{nombre}": float((err**2).mean().item()),
                f"mae_{nombre}": float(err.abs().mean().item() * mmhg),
                f"mae_{nombre}_por_paciente": mae_por_paciente(
                    y_mmhg, pred_mmhg, gs[nombre]
                ),
                f"auc_{nombre}": _auc_hipertension(
                    y_mmhg, pred_mmhg, cfg.umbral_hipertension
                ),
            }
            return salida

        from src.modeling.diagnostico_capas import (
            diagnosticar,
            historial_a_tabla,
            normas_por_capa,
        )

        criterio, signo = _criterio_paciencia(cfg.criterio_paciencia)
        self.historial_ = []
        self.historial_capas_ = []
        mejor_val, mejor_estado, sin_mejora = float("inf"), None, 0
        mejor_perdida = float("inf")
        n = len(ys["train"])
        gen = torch.Generator(device="cpu").manual_seed(cfg.semilla)
        for epoca in range(1, cfg.epocas + 1):
            modelo.train()
            perm = torch.randperm(n, generator=gen)
            suma = 0.0
            for i in range(0, n, cfg.lote):
                idx = perm[i : i + cfg.lote].to(dev)
                opt.zero_grad()
                loss = perdida_lote(idx)
                loss.backward()
                normas = normas_por_capa(modelo) if cfg.registrar_capas else None
                opt.step()
                suma += float(loss.item()) * len(idx)
            if normas is not None:
                self.historial_capas_.append({"epoca": epoca, "capas": normas})
            fila: dict[str, float] = {"epoca": epoca, "perdida_lotes": suma / n}
            for nombre in conjuntos:
                fila.update(evaluar(nombre))
            self.historial_.append(fila)
            if verbose_cada and (epoca == 1 or epoca % verbose_cada == 0):
                texto = (
                    f"    época {epoca:4d}/{cfg.epocas} · MAE train "
                    f"{fila['mae_train']:6.2f} · val {fila['mae_val']:6.2f}"
                )
                if np.isfinite(fila.get("auc_val", np.nan)):
                    texto += f" · AUC val {fila['auc_val']:.3f}"
                if "mae_prueba" in fila:
                    texto += f" · pliegue prueba {fila['mae_prueba']:6.2f} mmHg"
                print(texto, flush=True)
            valor = fila.get(criterio, np.nan)
            if not np.isfinite(valor):
                valor = fila["perdida_val"]
                objetivo = valor
            else:
                objetivo = signo * valor
            perdida_val = fila["perdida_val"]
            mejora = objetivo < mejor_val - 1e-6 or (
                abs(objetivo - mejor_val) <= 1e-6 and perdida_val < mejor_perdida - 1e-6
            )
            if mejora:
                mejor_val, mejor_perdida, sin_mejora = objetivo, perdida_val, 0
                mejor_estado = copy.deepcopy(modelo.state_dict())
                self.mejor_epoca_ = epoca
            else:
                sin_mejora += 1
                if sin_mejora >= cfg.paciencia:
                    print(
                        f"    parada temprana en la época {epoca} "
                        f"(mejor época de validación: {self.mejor_epoca_})",
                        flush=True,
                    )
                    break
        if mejor_estado is not None:
            modelo.load_state_dict(mejor_estado)
        self._modelo = modelo
        if self.historial_capas_:
            self.diagnostico_capas_ = diagnosticar(
                historial_a_tabla(self.historial_capas_),
                self.mejor_epoca_ or len(self.historial_),
                n_pacientes_train=len(set(gs["train"])),
            )
            print(f"    [capas] {self.diagnostico_capas_['mensaje']}", flush=True)
        return self

    def predict(self, datos: dict[str, np.ndarray]) -> np.ndarray:
        import torch

        if self._est is None:
            raise RuntimeError("La red no está entrenada")
        dev = self._dispositivo()
        x, m, s = preparar_entradas(datos, self._est)
        self._modelo.eval()
        with torch.no_grad():
            pred, _ = self._modelo(
                torch.tensor(x, device=dev),
                torch.tensor(m, device=dev),
                torch.tensor(s, device=dev),
            )
        return pred.cpu().numpy() * float(self._est["de_y"][0]) + float(
            self._est["media_y"][0]
        )


def _subconjunto(d: dict[str, np.ndarray], sel: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[sel] for k, v in d.items()}


def _concatenar(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def figura_curvas(
    hist: pd.DataFrame,
    titulo: str,
    dummy_val: float,
    ruta: Path,
    mejor_epoca: int | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    colores = {"train": "#1f77b4", "val": "#d62728", "prueba": "#2ca02c"}
    nombres = {
        "train": "Entrenamiento (65 % pacientes)",
        "val": "Validación (20 %)",
        "prueba": "Pliegue de prueba (15 %)",
    }
    for parte, color in colores.items():
        if f"mae_{parte}" not in hist:
            continue
        ax1.plot(
            hist["epoca"], hist[f"perdida_{parte}"], color=color, label=nombres[parte]
        )
        ax2.plot(hist["epoca"], hist[f"mae_{parte}"], color=color, label=nombres[parte])
    if mejor_epoca is None:
        mejor_epoca = int(hist.loc[hist["perdida_val"].idxmin(), "epoca"])
    for ax in (ax1, ax2):
        ax.axvline(
            mejor_epoca,
            ls=":",
            color="black",
            label=f"Época elegida ({mejor_epoca})",
        )
        ax.set_xlabel("época")
    ax1.set_ylabel("Pérdida MSE (PAS normalizada)")
    ax1.set_title("Pérdida por época")
    ax2.axhline(
        dummy_val, ls="--", color="gray", label=f"Predecir la media ({dummy_val:.1f})"
    )
    ax2.set_ylabel("MAE de PAS (mmHg)")
    ax2.set_title("Error absoluto medio por época")
    ax1.legend(fontsize=8)
    ax2.legend(fontsize=8)
    fig.suptitle(titulo)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ruta


def entrenar_con_curvas(
    dir_secuencias: Path,
    out_dir: Path,
    figura_dir: Path,
    cfg: ConfigHibrida,
    fracciones: tuple[float, float] = (0.65, 0.20),
    auto_tamano: bool = True,
) -> dict[str, Any]:
    train = cargar_particion(dir_secuencias, "train")
    try:
        pool = _concatenar(train, cargar_particion(dir_secuencias, "val"))
    except FileNotFoundError:
        pool = train
    partes = repartir_pacientes_65(
        pool["sujeto"], pool["y_sbp"], cfg.semilla, fracciones
    )
    d_tr = _subconjunto(pool, partes["entrena"])
    d_va = _subconjunto(pool, partes["valida"])
    d_pr = _subconjunto(pool, partes["prueba"])
    if not len(d_va["y_sbp"]) or not len(d_tr["y_sbp"]):
        raise ValueError("Reparto 65/20/15 sin pacientes suficientes para validar.")
    n_pac_train = len(set(d_tr["sujeto"]))
    if auto_tamano:
        ajustada = dimensionar_para(n_pac_train, base=cfg)
        if contar_parametros(ajustada) < contar_parametros(cfg):
            print(
                f"[híbrida] tamaño ajustado a {n_pac_train} pacientes: "
                f"{contar_parametros(cfg):,} -> {contar_parametros(ajustada):,} "
                f"parámetros (LSTM {ajustada.oculto_lstm}u x{ajustada.capas_lstm}, "
                f"conv {ajustada.canales_conv})",
                flush=True,
            )
            cfg = ajustada
    dummy_val = float(np.mean(np.abs(d_va["y_sbp"] - d_tr["y_sbp"].mean())))
    print(
        f"[híbrida] pacientes: {len(set(d_tr['sujeto']))} entrenan / "
        f"{len(set(d_va['sujeto']))} validan / {len(set(d_pr['sujeto']))} prueban · "
        f"ventanas {len(d_tr['y_sbp'])}/{len(d_va['y_sbp'])}/{len(d_pr['y_sbp'])} · "
        f"dummy val {dummy_val:.2f} mmHg",
        flush=True,
    )
    red = RedHibrida(cfg)
    red.fit(d_tr, d_va, d_pr if len(d_pr["y_sbp"]) else None)
    hist = pd.DataFrame(red.historial_)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist.to_csv(out_dir / "historial_hibrida.csv", index=False)
    figura_curvas(
        hist,
        "Red híbrida LSTM ‖ convolucional · reparto 65/20/15 por paciente",
        dummy_val,
        figura_dir / "curva_epocas_hibrida.png",
        mejor_epoca=red.mejor_epoca_,
    )
    mejor = hist.loc[hist["epoca"] == (red.mejor_epoca_ or hist["epoca"].iloc[-1])]
    mejor = mejor.iloc[0].to_dict()
    resumen: dict[str, Any] = {
        "config": asdict(cfg),
        "fracciones": {
            "entrena": fracciones[0],
            "valida": fracciones[1],
            "prueba": round(1 - sum(fracciones), 4),
        },
        "pacientes": {p: len(set(pool["sujeto"][sel])) for p, sel in partes.items()},
        "mae_dummy_val": dummy_val,
        "criterio_paciencia": cfg.criterio_paciencia,
        "n_parametros": contar_parametros(cfg),
        "mejor_epoca": int(mejor["epoca"]),
        "epocas_corridas": len(hist),
        "metricas_mejor_epoca": {
            k: round(float(v), 3) for k, v in mejor.items() if k != "epoca"
        },
    }
    if len(d_pr["y_sbp"]):
        pred = red.predict(d_pr)
        resumen["pliegue_prueba_final"] = {
            "mae": round(float(np.mean(np.abs(pred - d_pr["y_sbp"]))), 3),
            "mae_por_paciente": round(
                mae_por_paciente(d_pr["y_sbp"], pred, d_pr["sujeto"]), 3
            ),
            "mae_dummy": round(
                float(np.mean(np.abs(d_pr["y_sbp"] - d_tr["y_sbp"].mean()))), 3
            ),
        }
    if red.historial_capas_:
        from src.modeling.diagnostico_capas import figura_pesos, historial_a_tabla

        tabla = historial_a_tabla(red.historial_capas_)
        tabla.to_csv(out_dir / "pesos_por_capa.csv", index=False)
        figura_pesos(
            tabla,
            red.mejor_epoca_ or int(hist["epoca"].iloc[-1]),
            figura_dir / "pesos_por_capa_hibrida.png",
            "Red híbrida · diagnóstico de capas",
        )
        resumen["diagnostico_capas"] = red.diagnostico_capas_
    (out_dir / "resumen_hibrida.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    try:
        import torch

        torch.save(red._modelo.state_dict(), out_dir / "hibrida_pesos.pt")
    except Exception as exc:  # noqa: BLE001
        print(f"[híbrida] AVISO: no se guardaron los pesos ({exc})", flush=True)
    return resumen


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FASE 3 - Bloque 11: red híbrida LSTM‖CNN")
    p.add_argument("--secuencias", type=Path, default=Path("data/processed/secuencias"))
    p.add_argument("--semilla", type=int, default=SEMILLA_DEFAULT)
    p.add_argument("--epocas", type=int, default=150)
    p.add_argument("--paciencia", type=int, default=20)
    p.add_argument("--frac-train", type=float, default=0.65)
    p.add_argument("--frac-val", type=float, default=0.20)
    p.add_argument(
        "--criterio",
        choices=("auc", "mae_paciente", "perdida"),
        default="auc",
        help="métrica que vigila la parada temprana",
    )
    p.add_argument(
        "--sin-auto-tamano",
        action="store_true",
        help="no ajustar el tamaño de la red al número de pacientes",
    )
    args = p.parse_args(argv)
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[híbrida] torch no está instalado (uv sync --locked lo instala).")
        return 1
    cfg_f3 = ConfigFase3(semilla=args.semilla)
    cfg = ConfigHibrida(
        semilla=args.semilla,
        epocas=args.epocas,
        paciencia=args.paciencia,
        criterio_paciencia=args.criterio,
    )
    resumen = entrenar_con_curvas(
        args.secuencias,
        cfg_f3.out_base / "hibrida",
        cfg_f3.figura_dir,
        cfg,
        fracciones=(args.frac_train, args.frac_val),
        auto_tamano=not args.sin_auto_tamano,
    )
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
