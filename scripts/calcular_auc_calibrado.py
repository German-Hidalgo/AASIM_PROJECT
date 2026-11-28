from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

if __name__ == "__main__":
    from src.modeling.evaluacion_calibrado import main

    sys.exit(main(["--solo-metricas", *sys.argv[1:]]))
