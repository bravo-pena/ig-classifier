import pandas as pd

from ig_classifier.paso2_io import (
    PLANILLA_ID_COLUMNS,
    PLANILLA_TAIL_COLUMNS,
    build_planilla,
    planilla_columns,
    read_paso1_excel,
)
from ig_classifier.pipeline import pipeline_paso2


def _classified(synthetic_paso1_xlsx, tiny_model) -> pd.DataFrame:
    df = read_paso1_excel(synthetic_paso1_xlsx)
    df, _ = pipeline_paso2(df, tiny_model, depth=4, model_version="test-model")
    return df


def test_one_row_per_segment_with_aims(synthetic_paso1_xlsx, tiny_model):
    df = _classified(synthetic_paso1_xlsx, tiny_model)
    planilla = build_planilla(df)
    assert len(planilla) == df["segment_id"].nunique() == 4
    assert planilla["AIM.n"].sum() == len(df) == 5


def test_slots_follow_team_layout(synthetic_paso1_xlsx, tiny_model):
    df = _classified(synthetic_paso1_xlsx, tiny_model)
    planilla = build_planilla(df)
    # max 2 AIMs in the fixture -> slots .1 and .2 only
    assert list(planilla.columns) == planilla_columns(2)
    assert list(planilla.columns[:5]) == PLANILLA_ID_COLUMNS
    assert list(planilla.columns[-4:]) == PLANILLA_TAIL_COLUMNS

    two = planilla.set_index("segment_id").loc["seg_0002"]
    assert two["AIM.n"] == 2
    assert str(two["specificAIM.1"]).startswith("Los socios deberán pagar")
    assert str(two["specificAIM.2"]).startswith("la junta convocará")
    assert two["TYPE.1"] in {"AGG", "BOU", "CHO", "INF", "PAY", "POS", "SCO"}
    assert 0 <= two["TYPE.1.conf"] <= 1
    assert 0 <= two["TAXON.2.conf"] <= 1

    one = planilla.set_index("segment_id").loc["seg_0003"]
    assert one["AIM.n"] == 1
    assert pd.isna(one["specificAIM.2"])


def test_excerpt_is_segment_text(synthetic_paso1_xlsx, tiny_model):
    df = _classified(synthetic_paso1_xlsx, tiny_model)
    planilla = build_planilla(df).set_index("segment_id")
    assert planilla.loc["seg_0006", "excerpt"].startswith("Se prohíbe el riego")


def test_needs_review_aggregates_over_aims(synthetic_paso1_xlsx, tiny_model):
    df = _classified(synthetic_paso1_xlsx, tiny_model)
    planilla = build_planilla(df).set_index("segment_id")
    by_seg = df.groupby("segment_id")["needs_review"].any()
    for seg_id, expected in by_seg.items():
        assert planilla.loc[seg_id, "needs_review"] == expected
