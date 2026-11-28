import numpy as np
import sys
from pathlib import Path
from scipy.signal import peak_prominences
sys.path.insert(0, ".")
from src.features.signal_features import detectar_picos_ppg, filtrar_ppg
from src.preprocessing.filters import FilterConfig, apply_filter_chain
from src.sqi.quality_assessment import pan_tompkins_detector

FS, SPLITS = 125.0, Path(sys.argv[1] if len(sys.argv) > 1 else "data/splits")
rutas = sorted(SPLITS.glob("train/*/senales.npz"))[:40]
if not rutas:
    sys.exit(f"No hay senales.npz en {SPLITS}/train/*/")
ret, prom_rel, picos_v = [], [], []
n_lat = n_sin = n_plano = 0
for ruta in rutas:
    with np.load(ruta) as z:
        ecg, ppg, flags = z["ecg"], z["ppg"], z["quality_flag"]
    for j in [k for k in range(ecg.shape[0]) if int(flags[k]) == 0][:6]:
        s = ppg[j].astype(float)
        if not np.all(np.isfinite(s)) or np.ptp(s) == 0:
            n_plano += 1
            continue
        r = np.asarray(pan_tompkins_detector(
            apply_filter_chain(ecg[j].astype(float), FilterConfig(FS)).signal, FS), dtype=int)
        pf = filtrar_ppg(s, FS)
        q = np.sort(detectar_picos_ppg(pf, FS))
        picos_v.append(len(q))
        rango = float(np.percentile(pf, 95) - np.percentile(pf, 5))
        if rango > 0 and len(q):
            prom_rel += (peak_prominences(pf, q)[0] / rango).tolist()
        for ri in r:
            n_lat += 1
            post = q[q > ri]
            if len(post):
                ret.append((post[0] - ri) / FS * 1e3)
            else:
                n_sin += 1
d = np.asarray(ret)
print(f"pacientes {len(rutas)} · latidos {n_lat} · ventanas PPG plano {n_plano}")
print(f"picos PPG por ventana (mediana): {np.median(picos_v) if picos_v else 0:.0f}")
if prom_rel:
    print(f"prominencia relativa detectada (mediana): {np.median(prom_rel):.2f}  [umbral exigido 0.30]")
print(f"latidos SIN ningun pico PPG posterior: {n_sin} ({100*n_sin/max(n_lat,1):.1f} %)")
if len(d):
    print("retardo R -> primer pico PPG (ms), sin restringir ventana:")
    print("  " + " · ".join(f"p{p}={np.percentile(d,p):.0f}" for p in (5,25,50,75,95)))
    print(f"\nDENTRO de la ventana actual [100,600] ms: {100*((d>=100)&(d<=600)).mean():.1f} %")
    for lo, hi in [(50,600),(100,800),(50,1000),(0,1200)]:
        print(f"  ventana [{lo},{hi}] ms -> {100*((d>=lo)&(d<=hi)).mean():.1f} %")
