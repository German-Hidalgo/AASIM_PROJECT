from __future__ import annotations

import pandas as pd

from src.modeling.modo_calibrado import columnas_delta


def test_columnas_delta_sin_demografia() -> None:
    ev = pd.DataFrame(
        columns=[
            "delta_feat_demo_edad",
            "delta_feat_demo_sexo_m",
            "delta_feat_pat_pie_media_ms",
            "delta_feat_ppg_rms",
            "subject_id",
        ]
    )
    assert columnas_delta(ev, True) == ["delta_feat_pat_pie_media_ms", "delta_feat_ppg_rms"]
    assert columnas_delta(ev, False) == ["delta_feat_ppg_rms"]
