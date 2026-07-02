"""Rule-based verb normalization for Paso 2 (no ML, no spaCy).

The contract's `verb_normalized` is filled deterministically, in order of
preference:

1. spaCy lemma from the Paso 1 technical sidecar (best source — computed with
   full parse context during Paso 1);
2. exact match of the surface trigger against the lexicon's canonical forms
   (`VERB_META`, 1,730 bilingual entries);
3. Spanish infinitive heuristic: strip common conjugation endings and try
   ar/er/ir infinitives against the lexicon;
4. fall back to the raw lowercased trigger and let the caller flag
   `verb_not_in_lexicon`.

`lookup_verb_type` (TYPE suggested by the lexicon) is reused as a baseline
feature — a weak predictor on its own (legacy lesson: "ser" spans 5 types)
but cheap signal alongside TF-IDF.
"""

from __future__ import annotations

from .verb_lexicon import VERB_META, lookup_verb_type  # noqa: F401  (re-exported)

# Common Spanish conjugation endings, longest first so e.g. "deberán" tries
# "deber" before shorter stems. English needs no table: lexicon entries are
# base forms and triggers usually match exactly or via lemma.
_ES_SUFFIXES = [
    "aríamos", "eríamos", "iríamos", "áramos", "iéramos",
    "aremos", "eremos", "iremos", "ábamos", "íamos",
    "arían", "erían", "irían", "aría", "ería", "iría",
    "arán", "erán", "irán", "ará", "erá", "irá",
    "aban", "ían", "aba", "ía",
    "aron", "ieron", "ó", "ió",
    "amos", "emos", "imos",
    "an", "en", "a", "e",
]


def _es_infinitive_candidates(surface: str) -> list[str]:
    """Possible infinitives for a Spanish conjugated form (heuristic)."""
    out: list[str] = []
    for suf in _ES_SUFFIXES:
        if surface.endswith(suf) and len(surface) > len(suf) + 2:
            stem = surface[: -len(suf)]
            for inf in ("ar", "er", "ir"):
                cand = stem + inf
                if cand not in out:
                    out.append(cand)
    return out


def normalize_verb(trigger: str, lemma: str | None = None) -> tuple[str, bool]:
    """Normalize one trigger verb. Returns (verb_normalized, in_lexicon)."""
    lemma = (lemma or "").lower().strip()
    if lemma and lemma in VERB_META:
        return lemma, True
    surface = (trigger or "").lower().strip()
    if not surface:
        return lemma or "", bool(lemma and lemma in VERB_META)
    if surface in VERB_META:
        return surface, True
    for cand in _es_infinitive_candidates(surface):
        if cand in VERB_META:
            return cand, True
    # the sidecar lemma may be a valid normalization even outside the lexicon
    return (lemma or surface), False
