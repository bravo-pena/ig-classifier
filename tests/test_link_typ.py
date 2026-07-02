import pytest

from ig_classifier.link_typ import (
    CANONICAL_LINK_TYPES,
    link_tokens,
    normalize_link_typ,
)

# Representative free-text variants observed in the coder base (typos,
# dot/dash separators, ';'/'&' compounds) and their canonical mapping.
OBSERVED_VARIANTS = [
    ("LINK-grammar", "LINK-grammar", True),
    ("link-gramar", "LINK-grammar", True),
    ("LINK-grmmar", "LINK-grammar", True),
    ("link.aim", "LINK-aim", True),
    ("LINK-AIM", "LINK-aim", True),
    ("LINK-pay-grammar", "LINK-pay-grammar", True),
    ("link-pay-aim", "LINK-pay-aim", True),
    ("LINK-aim-grammar", "LINK-aim-grammar", True),
    ("LINK-grammar;LINK-aim", "LINK-grammar;LINK-aim", True),
    ("LINK-grammar & LINK-pay-aim", "LINK-grammar;LINK-pay-aim", True),
    ("LINK-pay", "LINK-pay-UNSPECIFIED", False),
    ("whatever", "UNRECOGNIZED", False),
]


@pytest.mark.parametrize("original,expected,recognized", OBSERVED_VARIANTS)
def test_normalizes_observed_variants(original, expected, recognized):
    normalized, ok = normalize_link_typ(original)
    assert normalized == expected
    assert ok == recognized


def test_link_tokens_dedup_and_filter():
    assert link_tokens("LINK-grammar;LINK-grammar") == ["LINK-grammar"]
    assert link_tokens("LINK-aim;LINK-grammar") == ["LINK-aim", "LINK-grammar"]
    assert link_tokens("UNRECOGNIZED;LINK-aim") == ["LINK-aim"]
    assert link_tokens("") == []
    assert link_tokens(None) == []


def test_canonical_set_is_frozen():
    assert CANONICAL_LINK_TYPES == [
        "LINK-grammar", "LINK-aim", "LINK-pay-grammar", "LINK-pay-aim",
        "LINK-aim-grammar",
    ]
