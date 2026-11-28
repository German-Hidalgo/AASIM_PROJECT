from __future__ import annotations

import pandas as pd

from src.modeling.validacion_cruzada import columnas_cv


def test_columnas_cv_excluye_pat_absoluta() -> None:
    df = pd.DataFrame(
        columns=[
            "subject_id",
            "feat_pat_pie_media_ms",
            "feat_pat_n_latidos",
            "feat_pat_pie_sd_ms",
            "feat_pat_valida",
            "feat_demo_edad",
        ]
    )
    assert columnas_cv(df) == ["feat_demo_edad", "feat_pat_pie_sd_ms", "feat_pat_valida"]
