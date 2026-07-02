"""LINK.typ normalization: free-text coder values -> 5 canonical link types.

Repairs the free-text variants observed in the coder base (typos like
`gramar`/`grmmar`, dot/dash separators, `;`/`&` compounds) into the 5
canonical link types; `tests/test_link_typ.py` covers representative variants.
"""

from __future__ import annotations

import re

CANONICAL_LINK_TYPES = [
    "LINK-grammar", "LINK-aim", "LINK-pay-grammar", "LINK-pay-aim", "LINK-aim-grammar",
]


def normalize_link_typ_token(token: str) -> str:
    """Map one free-text LINK.typ token to a canonical type or UNRECOGNIZED."""
    t = token.strip().lower()
    if not t:
        return ""
    # typo repairs observed in the base: gramar/grmmar/grammar, lnk/lin/link, l-i-n-k dots
    t = re.sub(r"gr[a]?m+a?r", "grammar", t)
    t = t.replace("--", "-").replace(".", "-")
    has_pay = "pay" in t
    has_grammar = "grammar" in t
    has_aim = "aim" in t
    if has_pay and has_grammar and not has_aim:
        return "LINK-pay-grammar"
    if has_pay and has_aim and not has_grammar:
        return "LINK-pay-aim"
    if has_pay and has_aim and has_grammar:
        return "UNRECOGNIZED"
    if has_pay:
        return "LINK-pay-UNSPECIFIED"
    if has_aim and has_grammar:
        return "LINK-aim-grammar"
    if has_grammar:
        return "LINK-grammar"
    if has_aim:
        return "LINK-aim"
    return "UNRECOGNIZED"


def normalize_link_typ(value: str) -> tuple[str, bool]:
    """Normalize a (possibly multi-valued) LINK.typ cell.

    Returns (normalized ';'-joined string, fully_recognized flag).
    Separators in the base: ';' (subtypes same rule) and '&' (across rule types).
    """
    tokens = re.split(r"[;&]", str(value))
    normed = [normalize_link_typ_token(tok) for tok in tokens if tok.strip()]
    ok = all(n in CANONICAL_LINK_TYPES for n in normed) and bool(normed)
    return ";".join(normed), ok


def link_tokens(normalized: str) -> list[str]:
    """Deduplicated canonical tokens of a normalized cell, document order.

    `LINK-grammar;LINK-grammar` -> [`LINK-grammar`]; non-canonical tokens
    (UNRECOGNIZED, LINK-pay-UNSPECIFIED) are dropped — rows carrying them are
    already flagged doubtful by the dataset builder.
    """
    seen: list[str] = []
    for tok in str(normalized or "").split(";"):
        if tok in CANONICAL_LINK_TYPES and tok not in seen:
            seen.append(tok)
    return seen
