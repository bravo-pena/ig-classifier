import re

import pandas as pd
import pytest
from openpyxl import load_workbook

from ig_classifier.paso2_io import PASO2_COLUMNS, read_paso1_excel
from ig_classifier.pipeline import pipeline_paso2, run_file

TOP3_RE = re.compile(r"^[A-Za-z][\w.-]* \d{1,3}%( \| [\w.-]+ \d{1,3}%){0,2}$")


@pytest.fixture()
def classified(synthetic_paso1_xlsx, tiny_model):
    df = read_paso1_excel(synthetic_paso1_xlsx)
    df, probs = pipeline_paso2(df, tiny_model, depth=4, model_version="test-model")
    return df, probs


def test_pipeline_fills_all_output_columns(classified):
    df, _ = classified
    for col in PASO2_COLUMNS:
        assert col in df.columns, col
    assert df["TYPE"].isin(["AGG", "BOU", "CHO", "INF", "PAY", "POS", "SCO"]).all()
    assert df["type_confidence"].between(0, 1).all()
    assert df["taxon_confidence"].between(0, 1).all()
    assert df["has_link_prob"].between(0, 1).all()
    assert (df["taxon_depth"] == "4").all()
    assert (df["model_version"] == "test-model").all()
    assert (df["taxonomy_version"] == "V4.0").all()


def test_probs_are_readable_top3(classified):
    df, _ = classified
    for col in ("type_probs", "taxon_probs", "link_typ_probs"):
        assert df[col].map(lambda s: bool(TOP3_RE.match(s))).all(), col


def test_review_flags_are_consistent(classified):
    df, _ = classified
    flagged = df["review_reason"] != ""
    assert (df["needs_review"] == flagged).all()
    low_type = df["type_confidence"] < 0.50
    assert (df.loc[low_type, "review_reason"].str.contains("low_type_confidence")).all()


def test_pipeline_rejects_empty_input(tiny_model):
    with pytest.raises(ValueError):
        pipeline_paso2(pd.DataFrame(), tiny_model, depth=4, model_version="x")


def test_run_file_end_to_end(synthetic_paso1_xlsx, tiny_model, tmp_path):
    out = tmp_path / "paso2_case999.xlsx"
    written = run_file(synthetic_paso1_xlsx, out, tiny_model,
                       model_version="test-model", depth=4)
    assert written == out and out.exists()
    wb = load_workbook(out, read_only=True)
    assert wb.sheetnames == ["planilla", "aims", "schema", "summary"]
    wb.close()
    aims = pd.read_excel(out, sheet_name="aims")
    assert list(aims.columns) == PASO2_COLUMNS
    assert len(aims) == 5
    schema = pd.read_excel(out, sheet_name="schema")
    assert set(schema["sheet"]) == {"planilla", "aims"}


def test_run_file_depth_max_reports_leaves(synthetic_paso1_xlsx, tiny_model, tmp_path):
    out = tmp_path / "paso2_case999_max.xlsx"
    run_file(synthetic_paso1_xlsx, out, tiny_model, model_version="m", depth=None)
    aims = pd.read_excel(out, sheet_name="aims")
    assert (aims["taxon_depth"] == "max").all()
    # rule_subtype is always the terminal argmax, present at any depth
    assert (aims["rule_subtype"].str.count(r"\.") >= 1).all()
