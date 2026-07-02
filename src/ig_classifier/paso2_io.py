"""Read the Paso 1 Excel into AIM-level rows; write the Paso 2 Excel.

Input contract: `docs/paso2_contract.md` (21 neutral columns, sheet
`segments`, optional sidecar `*_technical.json` with per-span lemmas).
Output mirrors the Paso 1 writer style (auto-filter, frozen panes, wrapped
text, amber fill on needs_review) with sheets `planilla` (team-style wide,
one row per segment) / `aims` (one row per AIM) / `schema` / `summary`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .targets import has_deontic, verb_features

PASO2_COLUMNS = [
    "case_id", "segment_id", "parent_segment_id", "segment_order", "article",
    "aim_idx", "aim_text", "aim_trigger", "verb_normalized", "verb_type_lexicon",
    "TYPE", "type_confidence", "type_probs",
    "TAXON", "taxon_confidence", "taxon_probs", "rule_subtype",
    "LINK", "has_link_prob", "LINK_typ", "link_typ_probs",
    "needs_review", "review_reason",
    "model_version", "taxonomy_version", "taxon_depth", "source_excel",
]

_SCHEMA_DESCRIPTIONS = {
    "case_id": "Case identifier (verbatim from Paso 1).",
    "segment_id": "Paso 1 segment this AIM belongs to.",
    "parent_segment_id": "Structural parent of the segment (list header), from Paso 1.",
    "segment_order": "Reading order of the segment in the document.",
    "article": "Structural article reference, from Paso 1.",
    "aim_idx": "1-based index of the AIM candidate within the segment.",
    "aim_text": "Candidate AIM fragment (one element of Paso 1's ' | ' join).",
    "aim_trigger": "Surface trigger verb/expression from Paso 1.",
    "verb_normalized": "Rule-based normalized verb (sidecar lemma > lexicon match > raw).",
    "verb_type_lexicon": "TYPE suggested by the verb lexicon (auxiliary signal, NOT the prediction).",
    "TYPE": "Predicted rule type (7 classes).",
    "type_confidence": "Probability of the predicted TYPE.",
    "type_probs": "Top-3 TYPE probabilities, e.g. 'PAY 81% | CHO 12% | BOU 4%'.",
    "TAXON": "Predicted taxon at the requested depth (rolled up from terminal leaves).",
    "taxon_confidence": "Probability of the predicted TAXON at that depth.",
    "taxon_probs": "Top-3 TAXON probabilities at that depth (same readable format as type_probs).",
    "rule_subtype": "Full terminal path (argmax over the 71 leaves), informative at any depth.",
    "LINK": "Related AIM id — EMPTY in v0 (pair-matching is a future phase).",
    "has_link_prob": "P(this AIM participates in a link).",
    "LINK_typ": "Canonical link tokens predicted (if has_link_prob >= 0.5).",
    "link_typ_probs": "Top-3 canonical link-token probabilities (same readable format as type_probs).",
    "needs_review": "True when a human should check this row.",
    "review_reason": "';'-separated reasons (low_type_confidence, low_taxon_confidence, verb_not_in_lexicon, empty_aim_text).",
    "model_version": "Paso 2 model that produced the predictions.",
    "taxonomy_version": "Rules-taxonomy version used.",
    "taxon_depth": "Depth requested for the TAXON column (1..4 or max).",
    "source_excel": "Paso 1 Excel file these rows came from.",
}

_COL_WIDTHS = {
    "segment_id": 11, "parent_segment_id": 11, "article": 9,
    "aim_text": 60, "aim_trigger": 14, "verb_normalized": 14,
    "TYPE": 7, "type_probs": 28, "TAXON": 18, "taxon_probs": 34,
    "rule_subtype": 20, "LINK_typ": 22, "link_typ_probs": 30,
    "review_reason": 26, "model_version": 18, "source_excel": 22,
}
_REVIEW_FILL = "FFF3CD"


# ── formatting helpers ────────────────────────────────────────────
def format_top3(probs, classes: list[str]) -> str:
    """Readable top-3 probabilities: 'PAY 81% | CHO 12% | BOU 4%'."""
    probs = np.asarray(probs, dtype=float)
    idx = probs.argsort()[::-1][:3]
    return " | ".join(f"{classes[j]} {round(float(probs[j]) * 100)}%" for j in idx)


# ── input ─────────────────────────────────────────────────────────
def read_paso1_excel(path: str | Path,
                     technical_path: str | Path | None = None) -> pd.DataFrame:
    """Explode the Paso 1 segments sheet into one row per AIM candidate.

    `technical_path` overrides the sidecar auto-detection (`<stem>_technical.json`
    next to the input). Without a sidecar the pipeline degrades gracefully:
    triggers come from the Excel column and verbs fall back to the lexicon.
    """
    path = Path(path)
    seg = pd.read_excel(path, sheet_name="segments")
    sidecar: dict = {}
    tech_path = Path(technical_path) if technical_path is not None \
        else path.with_name(path.stem + "_technical.json")
    if tech_path.exists():
        sidecar = json.loads(tech_path.read_text(encoding="utf-8"))

    rows: list[dict] = []
    cand_mask = seg["has_own_aim_candidate"].fillna(False).astype(bool) & \
        (seg["aim_text_candidate"].fillna("").astype(str).str.strip() != "")
    for _, r in seg.loc[cand_mask].iterrows():
        candidates = [c.strip() for c in str(r["aim_text_candidate"]).split(" | ")]
        spans = (sidecar.get(str(r["segment_id"]), {}) or {}).get("spans", [])
        triggers = [str(t).strip() for t in str(r.get("aim_trigger_candidate") or "").split(" | ")]
        for i, cand in enumerate(candidates):
            # sidecar spans align 1:1 with candidates; the Excel trigger join
            # drops empty surfaces, so prefer the sidecar
            if i < len(spans):
                trigger = spans[i].get("surface") or ""
                lemma = spans[i].get("lemma") or ""
            else:
                trigger = triggers[i] if i < len(triggers) else ""
                lemma = ""
            rows.append({
                "case_id": r["case_id"],
                "segment_id": r["segment_id"],
                "parent_segment_id": r.get("parent_segment_id"),
                "segment_order": r.get("segment_order"),
                "article": r.get("article"),
                "aim_idx": i + 1,
                "aim_text": cand,
                "aim_trigger": trigger,
                "trigger_lemma": lemma,
                "context_text": str(r["segment_text"]),
                "source_excel": path.name,
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    vf = pd.DataFrame(
        [verb_features(t.aim_trigger or t.aim_text, t.trigger_lemma or None)
         for t in df.itertuples()], index=df.index)
    df = pd.concat([df, vf], axis=1)
    # language-free deontic check: either regex may fire
    df["has_deontic"] = [has_deontic(t, "es") or has_deontic(t, "en")
                         for t in df["context_text"]]
    return df


# ── planilla (team-style wide sheet) ──────────────────────────────
PLANILLA_MAX_AIMS = 12  # slot cap, mirrors the team workbook (.1 - .12)
PLANILLA_ID_COLUMNS = ["case_id", "segment_id", "article", "excerpt", "AIM.n"]
PLANILLA_TAIL_COLUMNS = ["needs_review", "model_version", "taxonomy_version", "taxon_depth"]
_PLANILLA_SLOT_FIELDS = [
    "specificAIM.{i}", "TYPE.{i}", "TYPE.{i}.conf", "TAXON.{i}", "TAXON.{i}.conf",
    "LINK.typ.{i}", "LINK.{i}.prob", "review.{i}",
]

_PLANILLA_SCHEMA = [
    ("case_id", "Case identifier (verbatim from Paso 1)."),
    ("segment_id", "Paso 1 segment (one planilla row per segment with >=1 AIM candidate)."),
    ("article", "Structural article reference, from Paso 1."),
    ("excerpt", "Segment text (verbatim from Paso 1 segment_text)."),
    ("AIM.n", "Number of AIM candidates classified in this segment."),
    ("specificAIM.{i}", "Text of AIM candidate i (i = 1..12, mirrors the team workbook)."),
    ("TYPE.{i}", "Predicted rule type of AIM i (7 classes)."),
    ("TYPE.{i}.conf", "Probability of TYPE.{i} (0-1, 2 decimals)."),
    ("TAXON.{i}", "Predicted taxon of AIM i at the requested depth."),
    ("TAXON.{i}.conf", "Probability of TAXON.{i} (0-1, 2 decimals)."),
    ("LINK.typ.{i}", "Canonical link tokens predicted for AIM i (empty when P(link) < 0.5)."),
    ("LINK.{i}.prob", "P(AIM i participates in a link) (0-1, 2 decimals)."),
    ("review.{i}", "';'-separated review reasons for AIM i (empty when clean)."),
    ("needs_review", "True when any AIM of the segment needs human review."),
    ("model_version", "Paso 2 model that produced the predictions."),
    ("taxonomy_version", "Rules-taxonomy version used."),
    ("taxon_depth", "Depth requested for the TAXON columns (1..4 or max)."),
]


def planilla_columns(n_slots: int) -> list[str]:
    cols = list(PLANILLA_ID_COLUMNS)
    for i in range(1, n_slots + 1):
        cols.extend(f.format(i=i) for f in _PLANILLA_SLOT_FIELDS)
    return cols + list(PLANILLA_TAIL_COLUMNS)


def build_planilla(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot AIM-level rows into the team-style wide sheet.

    One row per segment; AIM slots follow the team workbook layout with a
    confidence column next to each prediction. Slots are capped at 12 —
    overflowing AIMs stay in the `aims` sheet and are counted in `summary`.
    """
    n_slots = max(1, min(int(df["aim_idx"].max()), PLANILLA_MAX_AIMS))
    rows: list[dict] = []
    for seg_id, g in df.groupby("segment_id", sort=False):
        first = g.iloc[0]
        row: dict = {
            "case_id": first["case_id"],
            "segment_id": seg_id,
            "article": first.get("article"),
            "excerpt": first.get("context_text", ""),
            "AIM.n": int(len(g)),
            "needs_review": bool(g["needs_review"].any()),
            "model_version": first["model_version"],
            "taxonomy_version": first["taxonomy_version"],
            "taxon_depth": first["taxon_depth"],
        }
        for t in g.itertuples():
            i = int(t.aim_idx)
            if i > PLANILLA_MAX_AIMS:
                continue
            row[f"specificAIM.{i}"] = t.aim_text
            row[f"TYPE.{i}"] = t.TYPE
            row[f"TYPE.{i}.conf"] = round(float(t.type_confidence), 2)
            row[f"TAXON.{i}"] = t.TAXON
            row[f"TAXON.{i}.conf"] = round(float(t.taxon_confidence), 2)
            row[f"LINK.typ.{i}"] = t.LINK_typ
            row[f"LINK.{i}.prob"] = round(float(t.has_link_prob), 2)
            row[f"review.{i}"] = t.review_reason
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=planilla_columns(n_slots))


def _format_planilla_sheet(ws, pdf: pd.DataFrame) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    widths = {"case_id": 8, "segment_id": 11, "article": 9, "excerpt": 60, "AIM.n": 6,
              "needs_review": 12, "model_version": 22, "taxonomy_version": 10,
              "taxon_depth": 8}
    for idx, col in enumerate(pdf.columns, start=1):
        if col.startswith("specificAIM."):
            w = 40
        elif col.startswith("TAXON.") and not col.endswith(".conf"):
            w = 18
        elif col.startswith(("review.", "LINK.typ.")):
            w = 22
        else:
            w = widths.get(col, 9)
        ws.column_dimensions[get_column_letter(idx)].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)

    wrap = Alignment(wrap_text=True, vertical="top")
    fill = PatternFill(start_color=_REVIEW_FILL, end_color=_REVIEW_FILL, fill_type="solid")
    wrap_cols = [j for j, c in enumerate(pdf.columns, start=1)
                 if c == "excerpt" or c.startswith("specificAIM.")]
    needs = pdf["needs_review"].tolist()
    for row_idx in range(2, len(pdf) + 2):
        for col_idx in wrap_cols:
            ws.cell(row=row_idx, column=col_idx).alignment = wrap
        if needs[row_idx - 2]:
            for col_idx in range(1, len(pdf.columns) + 1):
                ws.cell(row=row_idx, column=col_idx).fill = fill

    ws.auto_filter.ref = ws.dimensions
    # freeze the identity block (case_id..AIM.n) and the header row
    ws.freeze_panes = ws.cell(row=2, column=len(PLANILLA_ID_COLUMNS) + 1)


# ── output ────────────────────────────────────────────────────────
def _summary_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[tuple[str, str, object]] = []
    first = df.iloc[0] if len(df) else None
    rows.append(("document", "case_id", first["case_id"] if first is not None else None))
    rows.append(("document", "source_excel", first["source_excel"] if first is not None else ""))
    rows.append(("document", "model_version", first["model_version"] if first is not None else ""))
    rows.append(("document", "taxon_depth", first["taxon_depth"] if first is not None else ""))
    rows.append(("document", "n_aims", len(df)))
    rows.append(("document", "n_segments", df["segment_id"].nunique()))
    overflow = int((df["aim_idx"] > PLANILLA_MAX_AIMS).sum())
    if overflow:
        rows.append(("planilla", f"aims_beyond_slot_{PLANILLA_MAX_AIMS}", overflow))
    for val, n in df["TYPE"].value_counts().items():
        rows.append(("TYPE", str(val), int(n)))
    for val, n in df["TAXON"].value_counts().head(20).items():
        rows.append(("TAXON", str(val), int(n)))
    for val, n in df["needs_review"].value_counts().items():
        rows.append(("needs_review", str(val), int(n)))
    reasons = (df.loc[df["review_reason"] != "", "review_reason"]
               .str.split(";").explode().value_counts())
    for val, n in reasons.items():
        rows.append(("review_reason", str(val), int(n)))
    for col in ("type_confidence", "taxon_confidence", "has_link_prob"):
        rows.append(("mean_confidence", col, round(float(df[col].mean()), 4) if len(df) else None))
    return pd.DataFrame(rows, columns=["section", "key", "value"])


def _format_aims_sheet(ws, df: pd.DataFrame) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    n_cols = len(PASO2_COLUMNS)
    for idx, col in enumerate(PASO2_COLUMNS, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = _COL_WIDTHS.get(col, 10)
    for cell in ws[1]:
        cell.font = Font(bold=True)

    wrap = Alignment(wrap_text=True, vertical="top")
    fill = PatternFill(start_color=_REVIEW_FILL, end_color=_REVIEW_FILL, fill_type="solid")
    text_col = PASO2_COLUMNS.index("aim_text") + 1
    needs = df["needs_review"].tolist()
    for row_idx in range(2, len(df) + 2):
        ws.cell(row=row_idx, column=text_col).alignment = wrap
        if needs[row_idx - 2]:
            for col_idx in range(1, n_cols + 1):
                ws.cell(row=row_idx, column=col_idx).fill = fill

    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = ws.cell(row=2, column=PASO2_COLUMNS.index("aim_text") + 1)


def write_paso2_excel(df: pd.DataFrame, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    planilla = build_planilla(df)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        planilla.to_excel(writer, sheet_name="planilla", index=False)
        df[PASO2_COLUMNS].to_excel(writer, sheet_name="aims", index=False)
        schema_df = pd.DataFrame(
            [{"sheet": "planilla", "column": c, "description": d}
             for c, d in _PLANILLA_SCHEMA]
            + [{"sheet": "aims", "column": c, "description": _SCHEMA_DESCRIPTIONS[c]}
               for c in PASO2_COLUMNS])
        schema_df.to_excel(writer, sheet_name="schema", index=False)
        _summary_frame(df).to_excel(writer, sheet_name="summary", index=False)

        _format_planilla_sheet(writer.sheets["planilla"], planilla)
        _format_aims_sheet(writer.sheets["aims"], df)
        writer.sheets["schema"].column_dimensions["A"].width = 10
        writer.sheets["schema"].column_dimensions["B"].width = 22
        writer.sheets["schema"].column_dimensions["C"].width = 100
        for col, w in (("A", 18), ("B", 34), ("C", 40)):
            writer.sheets["summary"].column_dimensions[col].width = w
    return out_path
