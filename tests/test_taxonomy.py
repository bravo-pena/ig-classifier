import pytest

from ig_classifier.taxonomy import Taxonomy


@pytest.fixture(scope="module")
def tax() -> Taxonomy:
    return Taxonomy.from_markdown()


def test_tree_shape(tax):
    assert tax.roots() == ["AGG", "BOU", "CHO", "INF", "PAY", "POS", "SCO"]
    assert len(tax.nodes) == 107  # 7 roots + 100 subtypes
    assert len(tax.terminals()) == 71
    assert tax.max_depth() == 5  # CHO.mee.set.tim.dur


def test_known_nodes(tax):
    assert "CHO.act" in tax.nodes and not tax.nodes["CHO.act"].children
    assert "PAY.cri" in tax.nodes  # repo cell has a stray space: "PAY. cri"
    assert tax.nodes["INF.net.sub"].children == ["INF.net.sub.acc"]
    assert tax.nodes["CHO.mee.set.tim"].children == [
        "CHO.mee.set.tim.dur", "CHO.mee.set.tim.fre", "CHO.mee.set.tim.tim",
    ]


def test_resolve_terminal(tax):
    r = tax.resolve("CHO.act")
    assert (r.primary, r.resolution, r.multi) == ("CHO.act", "terminal", False)


def test_resolve_repairs_segment_typos(tax):
    # the base writes freq, the official tree says fre
    r = tax.resolve("CHO.mee.set.tim.freq")
    assert r.primary == "CHO.mee.set.tim.fre"
    assert r.resolution == "terminal"
    assert tax.resolve("pay. cri").primary == "PAY.cri"


def test_resolve_compound_keeps_first_and_flags_multi(tax):
    r = tax.resolve("INF.net.nod;INF.net.sub")
    assert r.primary == "INF.net.nod"
    assert r.resolution == "terminal"  # first token is a leaf
    assert r.multi and r.codes == ["INF.net.nod", "INF.net.sub"]


def test_resolve_corrected_base_variants(tax):
    # separators observed in the 2026-06-29 corrected base: ',' and '<'
    r = tax.resolve("POS.fun,POS.def")
    assert r.primary == "POS.fun" and r.multi
    r = tax.resolve("CHO.con.typ.eco<SCO.dom.res")
    assert r.codes == ["CHO.con.typ.eco", "SCO.dom.res"]
    # whole-token typo: son -> con (Consequence/Sanction)
    r = tax.resolve("PAY.son.san")
    assert (r.primary, r.resolution) == ("PAY.con.san", "terminal")


def test_resolve_intermediate_not_promoted(tax):
    # single leaf below it, but Subject != Accuracy: stays intermediate
    r = tax.resolve("INF.net.sub")
    assert (r.primary, r.resolution) == ("INF.net.sub", "intermediate")
    assert tax.resolve("CHO").resolution == "intermediate"


def test_resolve_garbage_and_missing(tax):
    assert tax.resolve("BASE").resolution == "unrecognized"
    assert tax.resolve(None).resolution == "missing"
    assert tax.resolve("nan").resolution == "missing"
    assert tax.resolve("  ").resolution == "missing"


def test_rollup_sums_to_ancestors(tax):
    probs = {"CHO.act": 0.5, "CHO.mon": 0.2, "POS.fun": 0.3}
    assert tax.rollup(probs, 1) == {"CHO": pytest.approx(0.7), "POS": pytest.approx(0.3)}
    # depth beyond a leaf's own depth keeps the leaf code
    deep = tax.rollup({"CHO.act": 1.0}, 3)
    assert deep == {"CHO.act": 1.0}
    # depth None = leaves untouched
    assert tax.rollup(probs, None) == probs


def test_rollup_consistency_across_depths(tax):
    leaves = tax.terminals()
    probs = {c: 1.0 / len(leaves) for c in leaves}
    for depth in (1, 2, 3, 4):
        rolled = tax.rollup(probs, depth)
        assert sum(rolled.values()) == pytest.approx(1.0)
    assert set(tax.rollup(probs, 1)) == set(tax.roots())
