import pandas as pd

from ig_classifier.paso2_io import format_top3, read_paso1_excel


def test_explodes_candidates_one_row_per_aim(synthetic_paso1_xlsx):
    df = read_paso1_excel(synthetic_paso1_xlsx)
    # 4 candidate-bearing segments, one of them with 2 AIMs
    assert len(df) == 5
    assert df["segment_id"].nunique() == 4
    assert (df["aim_idx"] >= 1).all()
    assert (df["aim_text"].str.strip() != "").all()
    two = df[df["segment_id"] == "seg_0002"]
    assert list(two["aim_idx"]) == [1, 2]
    assert list(two["aim_trigger"]) == ["deberán pagar", "convocará"]


def test_segments_without_candidates_are_skipped(synthetic_paso1_xlsx):
    df = read_paso1_excel(synthetic_paso1_xlsx)
    assert not set(df["segment_id"]) & {"seg_0001", "seg_0005", "seg_0007", "seg_0008"}


def test_predict_side_columns_present(synthetic_paso1_xlsx):
    df = read_paso1_excel(synthetic_paso1_xlsx)
    for col in ("case_id", "segment_id", "context_text", "aim_trigger",
                "has_deontic", "verb_normalized", "verb_in_lexicon",
                "verb_type_lexicon", "source_excel"):
        assert col in df.columns


def test_explicit_technical_sidecar_feeds_lemmas(synthetic_paso1_xlsx,
                                                 synthetic_technical_json):
    # sidecar lives in another directory: auto-detection cannot find it
    plain = read_paso1_excel(synthetic_paso1_xlsx)
    with_tech = read_paso1_excel(synthetic_paso1_xlsx,
                                 technical_path=synthetic_technical_json)
    assert (plain["trigger_lemma"] == "").all()
    seg2 = with_tech[with_tech["segment_id"] == "seg_0002"]
    assert list(seg2["trigger_lemma"]) == ["pagar", "convocar"]
    # lexicon verbs resolve through the lemma
    assert seg2["verb_normalized"].tolist() == ["pagar", "convocar"]


def test_format_top3_readable():
    s = format_top3([0.807, 0.12, 0.04, 0.033], ["PAY", "CHO", "BOU", "AGG"])
    assert s == "PAY 81% | CHO 12% | BOU 4%"
    assert format_top3([1.0], ["CHO"]) == "CHO 100%"


def test_read_requires_segments_sheet(tmp_path):
    bad = tmp_path / "not_paso1.xlsx"
    pd.DataFrame({"a": [1]}).to_excel(bad, sheet_name="other", index=False)
    try:
        read_paso1_excel(bad)
        raised = False
    except ValueError:
        raised = True
    assert raised
