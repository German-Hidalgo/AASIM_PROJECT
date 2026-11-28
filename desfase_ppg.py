import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, ".")
from src.features.signal_features import detectar_picos_ppg, filtrar_ppg
from src.preprocessing.filters import FilterConfig, apply_filter_chain
from src.sqi.quality_assessment import pan_tompkins_detector

FS, SPLITS = 125.0, Path(sys.argv[1] if len(sys.argv) > 1 else "data/splits")
rutas = sorted(SPLITS.glob("train/*/senales.npz"))[:40]
if not rutas:
    sys.exit(f"No hay senales.npz en {SPLITS}/train/*/")
med_pac, sd_intra, todos = [], [], []
for ruta in rutas:
    with np.load(ruta) as z:
        ecg, ppg, flags = z["ecg"], z["ppg"], z["quality_flag"]
    dpac = []
    for j in [k for k in range(ecg.shape[0]) if int(flags[k]) == 0][:6]:
        s = ppg[j].astype(float)
        if not np.all(np.isfinite(s)) or np.ptp(s) == 0:
            continue
        r = np.asarray(pan_tompkins_detector(
            apply_filter_chain(ecg[j].astype(float), FilterConfig(FS)).signal, FS), dtype=int)
        q = np.sort(detectar_picos_ppg(filtrar_ppg(s, FS), FS))
        if len(r) < 3 or len(q) < 3:
            continue
        rr = float(np.median(np.diff(r))) / FS * 1e3
        for ri in r:
            dd = (q - ri) / FS * 1e3
            k = int(np.argmin(np.abs(dd)))
            if abs(dd[k]) <= rr / 2:
                dpac.append(float(dd[k]))
    if len(dpac) >= 10:
        a = np.asarray(dpac)
        med_pac.append(float(np.median(a)))
        sd_intra.append(float(np.std(a)))
        todos += dpac
t, m, s_ = np.asarray(todos), np.asarray(med_pac), np.asarray(sd_intra)
print(f"pacientes {len(m)} · latidos emparejados {len(t)}")
print("\nDESFASE R -> pico PPG mas cercano (ms, con signo):")
print("  " + " · ".join(f"p{p}={np.percentile(t,p):.0f}" for p in (5,25,50,75,95)))
print(f"\nMediana del desfase POR PACIENTE: {np.median(m):.0f} ms")
print(f"  dispersion ENTRE pacientes (DE): {m.std():.1f} ms  [min {m.min():.0f} / max {m.max():.0f}]")
print(f"  dispersion DENTRO del paciente (DE mediana): {np.median(s_):.1f} ms")
print("\nLECTURA:")
if np.median(s_) < 40:
    print("  variacion latido a latido PEQUENA -> el desfase es estable; el PAT")
    print("  relativo (respecto a la mediana del paciente) SI es utilizable.")
else:
    print("  variacion latido a latido GRANDE -> el emparejamiento es inestable;")
    print("  hace falta revisar la alineacion antes de usar el PAT.")
if m.std() > 30:
    print("  el desfase cambia MUCHO entre pacientes -> hay que corregirlo por paciente.")
else:
    print("  el desfase es parecido en todos los pacientes -> corrección global posible.")
