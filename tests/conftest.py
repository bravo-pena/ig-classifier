"""Shared fixtures: a synthetic Paso 1 Excel and a tiny trained model.

No private data and no downloads: the Excel is generated from scratch with
the 21-column Paso 1 contract, and `tiny_model` is a real Paso2Baseline
trained on ~50 synthetic rows (fits in well under a second), so the whole
suite runs offline in CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ig_classifier.model import Paso2Baseline
from ig_classifier.taxonomy import Taxonomy

PASO1_COLUMNS = [
    "case_id", "system", "segment_id", "parent_segment_id", "segment_order",
    "title", "chapter", "article", "segment_type", "is_list_item",
    "is_substantive", "segment_text", "aim_n_suggested", "aim_text_candidate",
    "aim_trigger_candidate", "aim_candidate_confidence",
    "has_own_aim_candidate", "needs_review", "review_reason",
    "model_version", "source_base",
]


def _segment(seg_id: str, order: int, seg_type: str, text: str, *,
             candidate: str = "", trigger: str = "", parent: str | None = None,
             substantive: bool = True, aim_n: int | None = None) -> dict:
    has_cand = bool(candidate)
    return {
        "case_id": 999, "system": "Irrigation", "segment_id": seg_id,
        "parent_segment_id": parent, "segment_order": order,
        "title": None, "chapter": None, "article": f"Art. {order}",
        "segment_type": seg_type, "is_list_item": seg_type == "list_item",
        "is_substantive": substantive, "segment_text": text,
        "aim_n_suggested": aim_n if aim_n is not None else (1 if has_cand else 0),
        "aim_text_candidate": candidate, "aim_trigger_candidate": trigger,
        "aim_candidate_confidence": 0.93 if has_cand else None,
        "has_own_aim_candidate": has_cand, "needs_review": False,
        "review_reason": "", "model_version": "synthetic",
        "source_base": "synthetic_regulation.md",
    }


def make_paso1_frame() -> pd.DataFrame:
    rows = [
        _segment("seg_0001", 1, "heading", "REGLAMENTO INTERNO DE LA COMUNIDAD DE REGANTES",
                 substantive=False),
        _segment("seg_0002", 2, "body_sentence",
                 "Los socios deberán pagar la cuota anual y la junta convocará "
                 "la asamblea general una vez al año.",
                 candidate="Los socios deberán pagar la cuota anual | "
                           "la junta convocará la asamblea general",
                 trigger="deberán pagar | convocará", aim_n=2),
        _segment("seg_0003", 3, "body_sentence",
                 "Los infractores serán sancionados por la directiva.",
                 candidate="Los infractores serán sancionados por la directiva",
                 trigger="serán sancionados"),
        _segment("seg_0004", 4, "list_header",
                 "Los miembros deberán cumplir las siguientes obligaciones:",
                 candidate="Los miembros deberán cumplir las siguientes obligaciones",
                 trigger="deberán cumplir"),
        _segment("seg_0005", 5, "list_item", "a) asistir a las reuniones convocadas;",
                 parent="seg_0004"),
        _segment("seg_0006", 6, "body_sentence",
                 "Se prohíbe el riego fuera del turno asignado.",
                 candidate="Se prohíbe el riego fuera del turno asignado",
                 trigger="prohíbe"),
        _segment("seg_0007", 7, "body_sentence",
                 "El canal principal tiene tres compuertas de distribución."),
        _segment("seg_0008", 8, "signature", "El Presidente de la Comunidad",
                 substantive=False),
    ]
    return pd.DataFrame(rows, columns=PASO1_COLUMNS)


def write_paso1_excel_fixture(path: Path) -> Path:
    frame = make_paso1_frame()
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="segments", index=False)
    return path


@pytest.fixture()
def synthetic_paso1_xlsx(tmp_path: Path) -> Path:
    return write_paso1_excel_fixture(tmp_path / "paso1_case999.xlsx")


@pytest.fixture()
def synthetic_technical_json(tmp_path: Path) -> Path:
    sidecar = {
        "seg_0002": {"spans": [
            {"surface": "deberán pagar", "lemma": "pagar"},
            {"surface": "convocará", "lemma": "convocar"},
        ]},
        "seg_0003": {"spans": [{"surface": "serán sancionados", "lemma": "sancionar"}]},
    }
    path = tmp_path / "sidecar" / "paso1_case999_technical.json"
    path.parent.mkdir()
    path.write_text(json.dumps(sidecar, ensure_ascii=False), encoding="utf-8")
    return path


# ── tiny trained model ────────────────────────────────────────────
_TRAIN_LEAVES = [
    # (leaf, TYPE, aim template, verb_type_lexicon, has_link, link_tokens)
    ("CHO.act", "CHO", "los socios deberán asistir a la reunión {i}",
     "CHO", True, "LINK-grammar"),
    ("PAY.con.san", "PAY", "los infractores serán sancionados con multa {i}",
     "PAY", True, "LINK-aim"),
    ("BOU.eli.mem", "BOU", "podrán ser miembros los propietarios del sector {i}",
     "BOU", False, ""),
    ("CHO.mee.set.tim.fre", "CHO", "la asamblea se celebrará {i} veces al año",
     "CHO", False, ""),
    ("CHO.mee.set.tim.tim", "CHO", "la reunión ordinaria será en el mes {i}",
     "CHO", True, "LINK-grammar"),
    ("SCO.dom.res", "SCO", "el reglamento regula el uso del agua del canal {i}",
     "none", False, ""),
]


def make_training_frame(reps: int = 8) -> pd.DataFrame:
    rows = []
    for leaf, typ, template, verb_type, has_link, tokens in _TRAIN_LEAVES:
        for i in range(reps):
            aim = template.format(i=i + 1)
            rows.append({
                "aim_text": aim,
                "context_text": f"Artículo {i + 1}. {aim}.",
                "verb_type_lexicon": verb_type,
                "has_deontic": "deberán" in aim or "podrán" in aim,
                "type_target": typ,
                "taxon_resolution": "terminal",
                "taxon_primary": leaf,
                "has_link": has_link,
                "link_tokens": tokens,
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def tiny_model() -> Paso2Baseline:
    taxonomy = Taxonomy.from_markdown()
    return Paso2Baseline(taxonomy).fit(make_training_frame())
