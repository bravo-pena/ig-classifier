"""Paso 2 inference pipeline: Paso 1 Excel -> classified AIMs -> Paso 2 Excel.

The model always predicts over the 71 terminal leaves of the Rules-taxonomy;
the reported TAXON depth (1..4 or ``None`` = terminal leaves) is derived by
rolling the fused leaf distribution up the official tree, so every depth is
consistent by construction.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .model import Paso2Baseline
from .paso2_io import format_top3, read_paso1_excel, write_paso2_excel

TYPE_REVIEW_THRESHOLD = 0.50
TAXON_REVIEW_THRESHOLD = 0.40


def pipeline_paso2(
    df: pd.DataFrame,
    model: Paso2Baseline,
    depth: int | None,
    model_version: str,
) -> tuple[pd.DataFrame, dict]:
    """Classify AIM rows (from `read_paso1_excel`) in place.

    Returns ``(df, probs)`` where ``probs`` is the raw output of
    :meth:`Paso2Baseline.predict_proba` (full leaf distribution included),
    so callers can persist it or re-derive other depths without re-predicting.
    """
    if df.empty:
        raise ValueError(
            "No AIM candidates in the input — expected rows where "
            "has_own_aim_candidate is True and aim_text_candidate is non-empty."
        )
    probs = model.predict_proba(df, fuse_type=True)

    # TYPE
    t_classes = probs["type_classes"]
    t_arg = probs["type_probs"].argmax(axis=1)
    df["TYPE"] = [t_classes[j] for j in t_arg]
    df["type_confidence"] = probs["type_probs"].max(axis=1).round(4)
    df["type_probs"] = [format_top3(p, t_classes) for p in probs["type_probs"]]

    # TAXON at requested depth (roll-up of the fused leaf distribution)
    p_d, labels_d = model.leaf_to_depth(probs["leaf_probs"], probs["leaf_classes"], depth)
    d_arg = p_d.argmax(axis=1)
    df["TAXON"] = [labels_d[j] for j in d_arg]
    df["taxon_confidence"] = p_d.max(axis=1).round(4)
    df["taxon_probs"] = [format_top3(p, labels_d) for p in p_d]
    leaf_classes = probs["leaf_classes"]
    df["rule_subtype"] = [leaf_classes[j] for j in probs["leaf_probs"].argmax(axis=1)]

    # LINK
    df["LINK"] = ""  # pair-matching: future phase
    df["has_link_prob"] = probs["has_link_prob"].round(4)
    lt_classes = probs["link_typ_classes"]
    lt_probs = probs["link_typ_probs"]
    tokens_out = []
    for i in range(len(df)):
        if probs["has_link_prob"][i] >= 0.5:
            toks = [lt_classes[k] for k in range(len(lt_classes)) if lt_probs[i, k] >= 0.5]
            if not toks:
                toks = [lt_classes[int(lt_probs[i].argmax())]]
            tokens_out.append(";".join(toks))
        else:
            tokens_out.append("")
    df["LINK_typ"] = tokens_out
    df["link_typ_probs"] = [format_top3(lt_probs[i], lt_classes) for i in range(len(df))]

    # review flags
    reasons = []
    for row in df.itertuples():
        r = []
        if row.type_confidence < TYPE_REVIEW_THRESHOLD:
            r.append("low_type_confidence")
        if row.taxon_confidence < TAXON_REVIEW_THRESHOLD:
            r.append("low_taxon_confidence")
        if not row.verb_in_lexicon:
            r.append("verb_not_in_lexicon")
        if not str(row.aim_text).strip():
            r.append("empty_aim_text")
        reasons.append(";".join(r))
    df["review_reason"] = reasons
    df["needs_review"] = df["review_reason"] != ""

    df["model_version"] = model_version
    df["taxonomy_version"] = model.taxonomy.version
    df["taxon_depth"] = "max" if depth is None else str(depth)
    return df, probs


def run_file(
    input_path: str | Path,
    output_path: str | Path,
    model: Paso2Baseline,
    model_version: str,
    depth: int | None = 4,
    technical_path: str | Path | None = None,
    write_parquet: bool = False,
) -> Path:
    """Read a Paso 1 Excel, classify, and write the Paso 2 Excel.

    ``technical_path`` optionally points to the Paso 1 ``*_technical.json``
    sidecar (per-span lemmas improve verb normalization); when omitted, a
    sidecar next to the input is auto-detected and the pipeline degrades
    gracefully without one. ``write_parquet`` also saves a parquet next to
    the Excel with the full leaf distribution (requires pyarrow).
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    df = read_paso1_excel(input_path, technical_path=technical_path)
    df, probs = pipeline_paso2(df, model, depth, model_version)
    xlsx = write_paso2_excel(df, output_path)

    if write_parquet:
        leaf_classes = probs["leaf_classes"]
        side = df.copy()
        side["leaf_probs"] = [
            json.dumps({leaf_classes[k]: round(float(probs["leaf_probs"][i, k]), 5)
                        for k in range(len(leaf_classes))
                        if probs["leaf_probs"][i, k] >= 1e-4}, ensure_ascii=False)
            for i in range(len(df))
        ]
        try:
            side.to_parquet(output_path.with_suffix(".parquet"), index=False)
        except ImportError as exc:
            raise ImportError(
                "Writing the parquet sidecar requires pyarrow — install "
                "ig-classifier[parquet]."
            ) from exc
    return xlsx
