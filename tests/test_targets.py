from ig_classifier.targets import has_deontic, type_target, verb_features


def test_type_target_canonical_and_anomalies():
    assert type_target("CHO") == "CHO"
    assert type_target(" pay ") == "PAY"
    assert type_target("BASE") is None
    assert type_target("base") is None
    assert type_target(None) is None
    assert type_target(float("nan")) is None


def test_has_deontic_es_en():
    assert has_deontic("Los regantes deberán pagar la cuota.", "es")
    assert has_deontic("El acta debe ser legible.", "es")
    assert not has_deontic("El canal principal tiene tres compuertas.", "es")
    assert has_deontic("Members shall attend the assembly.", "en")
    assert not has_deontic("The canal has three gates.", "en")


def test_verb_features_lexicon_and_fallback():
    vf = verb_features("sancionar")
    assert vf["verb_normalized"] == "sancionar"
    assert vf["verb_in_lexicon"] and vf["verb_type_lexicon"] == "PAY"
    # sidecar lemma wins over surface
    vf = verb_features("deberán pagar", lemma="pagar")
    assert vf["verb_normalized"] == "pagar"
    assert vf["verb_type_lexicon"] == "PAY"
    # out-of-lexicon falls back to raw, flagged
    vf = verb_features("xyzzy")
    assert vf["verb_normalized"] == "xyzzy"
    assert not vf["verb_in_lexicon"] and vf["verb_type_lexicon"] == "none"
    assert verb_features("")["verb_normalized"] == ""
