"""Pure target/feature derivations shared by the dataset builder and tests.

Everything here must be computable BOTH at train time (reference long +
v8 text) and at predict time (Paso 1 Excel), except `type_target`/taxon
resolution which only exist at train time.
"""

from __future__ import annotations

import re

from .verbs import lookup_verb_type, normalize_verb

TYPES = ("AGG", "BOU", "CHO", "INF", "PAY", "POS", "SCO")

# Deontic/modal markers (ported from the lab's verb_features.py — regex only,
# no spaCy). Used as a cheap boolean feature next to TF-IDF.
DEONTIC_RE_ES = re.compile(
    r"\b(debe(?:n)?|debera(?:n)?|deberá(?:n)?|podra(?:n)?|podrá(?:n)?|puede(?:n)?|"
    r"tendr[aá](?:n)?\s+que|habr[aá](?:n)?\s+de|"
    r"corresponde(?:ra|rá)?|queda(?:n)?\s+(?:obligado|prohibido|facultado))\b",
    flags=re.IGNORECASE,
)
DEONTIC_RE_EN = re.compile(
    r"\b(shall|must|should|may|will|can|have\s+to|required\s+to|obligated\s+to)\b",
    flags=re.IGNORECASE,
)


def type_target(value: object) -> str | None:
    """Canonical TYPE or None (BASE/base anomalies and nulls stay out of training)."""
    s = str(value).strip().upper() if value is not None else ""
    return s if s in TYPES else None


def has_deontic(text: object, lang: str = "es") -> bool:
    s = "" if text is None else str(text)
    regex = DEONTIC_RE_EN if str(lang).lower().startswith("en") else DEONTIC_RE_ES
    return bool(regex.search(s))


def verb_features(aim_text: object, lemma: str | None = None) -> dict:
    """verb_normalized / verb_in_lexicon / verb_type_lexicon for one AIM."""
    raw = "" if aim_text is None else str(aim_text).strip()
    verb, in_lex = normalize_verb(raw, lemma)
    vtype = lookup_verb_type(verb) if in_lex else None
    return {
        "verb_normalized": verb,
        "verb_in_lexicon": in_lex,
        "verb_type_lexicon": vtype or "none",
    }
