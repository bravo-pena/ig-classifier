"""Pre-release smoke test: run the REAL model end-to-end on synthetic input.

Unlike the unit tests (which train a tiny model on the fly), this loads the
published joblib (~27 MB) and checks the full contract before any push:

    python scripts/smoke_test.py [model_dir_or_hf_id]

Default model ref: models/paso2_baseline_corr20260629 (local), or pass a
Hugging Face repo id such as bravo-pena/ig-classifier-1.0.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ig_classifier.model_hub import load_model, model_version_string  # noqa: E402
from ig_classifier.paso2_io import PASO2_COLUMNS, read_paso1_excel  # noqa: E402
from ig_classifier.pipeline import pipeline_paso2, run_file  # noqa: E402

PASO1_COLUMNS = [
    "case_id", "system", "segment_id", "parent_segment_id", "segment_order",
    "title", "chapter", "article", "segment_type", "is_list_item",
    "is_substantive", "segment_text", "aim_n_suggested", "aim_text_candidate",
    "aim_trigger_candidate", "aim_candidate_confidence",
    "has_own_aim_candidate", "needs_review", "review_reason",
    "model_version", "source_base",
]

# Synthetic Spanish regulation: clear deontic statements spanning several
# expected rule types (payment, sanction, membership, meetings, prohibition).
_SYNTHETIC_SEGMENTS = [
    ("Los socios deberán pagar la cuota anual fijada por la asamblea.",
     "Los socios deberán pagar la cuota anual fijada por la asamblea",
     "deberán pagar"),
    ("Los infractores serán sancionados con multa por la directiva.",
     "Los infractores serán sancionados con multa por la directiva",
     "serán sancionados"),
    ("Podrán ser miembros de la comunidad los propietarios de predios del sector.",
     "Podrán ser miembros de la comunidad los propietarios de predios del sector",
     "Podrán ser"),
    ("La asamblea general ordinaria se celebrará una vez al año.",
     "La asamblea general ordinaria se celebrará una vez al año",
     "se celebrará"),
    ("Se prohíbe el riego fuera del turno asignado por el repartidor.",
     "Se prohíbe el riego fuera del turno asignado por el repartidor",
     "prohíbe"),
    ("El secretario deberá llevar un registro actualizado de los socios.",
     "El secretario deberá llevar un registro actualizado de los socios",
     "deberá llevar"),
    ("La directiva convocará a reunión extraordinaria cuando lo soliciten "
     "dos tercios de los socios.",
     "La directiva convocará a reunión extraordinaria cuando lo soliciten "
     "dos tercios de los socios",
     "convocará"),
    ("Los turnos de riego se asignarán según la superficie regada. | "
     "Los reclamos deberán presentarse por escrito.",
     None, None),  # placeholder replaced below (two-AIM segment)
]


def _build_paso1_excel(path: Path) -> Path:
    rows = []
    for i, (text, cand, trig) in enumerate(_SYNTHETIC_SEGMENTS, start=1):
        if cand is None:  # two-AIM segment
            text = ("Los turnos de riego se asignarán según la superficie "
                    "regada y los reclamos deberán presentarse por escrito.")
            cand = ("Los turnos de riego se asignarán según la superficie regada"
                    " | los reclamos deberán presentarse por escrito")
            trig = "se asignarán | deberán presentarse"
        rows.append({
            "case_id": 998, "system": "Irrigation", "segment_id": f"seg_{i:04d}",
            "parent_segment_id": None, "segment_order": i, "title": None,
            "chapter": None, "article": f"Art. {i}", "segment_type": "body_sentence",
            "is_list_item": False, "is_substantive": True, "segment_text": text,
            "aim_n_suggested": cand.count(" | ") + 1, "aim_text_candidate": cand,
            "aim_trigger_candidate": trig, "aim_candidate_confidence": 0.9,
            "has_own_aim_candidate": True, "needs_review": False,
            "review_reason": "", "model_version": "smoke", "source_base": "smoke.md",
        })
    frame = pd.DataFrame(rows, columns=PASO1_COLUMNS)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="segments", index=False)
    return path


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    raise SystemExit(1)


def main() -> int:
    ref = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "models" / "paso2_baseline_corr20260629")
    print(f"[1/5] Loading model: {ref}")
    model, meta = load_model(ref)
    import sklearn
    trained_with = meta.get("sklearn")
    if trained_with and trained_with != sklearn.__version__:
        print(f"      WARN: pickle trained with sklearn {trained_with}, "
              f"running {sklearn.__version__}")
    print(f"      meta: run_id={meta.get('run_id')}, date={meta.get('date')}, "
          f"cv_type_macro_f1={meta.get('cv_type_macro_f1')}")

    print("[2/5] Checking the pickled taxonomy")
    tax = model.taxonomy
    if tax.roots() != ["AGG", "BOU", "CHO", "INF", "PAY", "POS", "SCO"]:
        fail(f"unexpected roots: {tax.roots()}")
    if len(tax.terminals()) != 71:
        fail(f"expected 71 terminal leaves, got {len(tax.terminals())}")
    if len(model.clf_taxon.classes_) < 50:
        fail(f"suspiciously few trained leaves: {len(model.clf_taxon.classes_)}")

    print("[3/5] End-to-end on a synthetic regulation (depth=4)")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        xlsx_in = _build_paso1_excel(tmp / "paso1_smoke.xlsx")
        out = run_file(xlsx_in, tmp / "paso2_smoke.xlsx", model,
                       model_version=model_version_string(ref, meta), depth=4)
        from openpyxl import load_workbook
        wb = load_workbook(out, read_only=True)
        if wb.sheetnames != ["planilla", "aims", "schema", "summary"]:
            fail(f"unexpected sheets: {wb.sheetnames}")
        wb.close()

        print("[4/5] Output contract")
        aims = pd.read_excel(out, sheet_name="aims")
        if list(aims.columns) != PASO2_COLUMNS:
            fail(f"aims columns differ from PASO2_COLUMNS: {list(aims.columns)}")
        for col in ("type_confidence", "taxon_confidence", "has_link_prob"):
            if not aims[col].between(0, 1).all():
                fail(f"{col} outside [0, 1]")
        if not aims["type_probs"].str.contains("%").all():
            fail("type_probs not in readable % format")
        planilla = pd.read_excel(out, sheet_name="planilla")
        if len(planilla) != aims["segment_id"].nunique():
            fail("planilla rows != segments with AIMs")
        if int(planilla["AIM.n"].sum()) != len(aims):
            fail("planilla AIM.n does not add up to the aims rows")

        print("[5/5] Prediction sanity")
        n_types = aims["TYPE"].nunique()
        if len(aims) >= 9 and n_types < 2:
            fail(f"degenerate TYPE distribution: {aims['TYPE'].value_counts().to_dict()}")
        pay_row = aims[aims["aim_text"].str.contains("pagar la cuota")]
        if len(pay_row) and float(pay_row.iloc[0]["type_confidence"]) <= 0.0:
            fail("zero confidence on a clear payment statement")
        print(f"      {len(aims)} AIMs, TYPE: {aims['TYPE'].value_counts().to_dict()}")
        print(f"      needs_review: {int(aims['needs_review'].sum())}/{len(aims)}")

    print("OK: smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
