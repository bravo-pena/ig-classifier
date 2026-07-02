import numpy as np
import pytest


@pytest.fixture()
def leaf_dist(tiny_model):
    classes = list(tiny_model.clf_taxon.classes_)
    rng = np.random.default_rng(7)
    p = rng.random((4, len(classes)))
    p = p / p.sum(axis=1, keepdims=True)
    return p, classes


def test_depth4_aggregates_depth5_leaves(tiny_model, leaf_dist):
    p, classes = leaf_dist
    assert {"CHO.mee.set.tim.fre", "CHO.mee.set.tim.tim"} <= set(classes)
    p4, labels4 = tiny_model.leaf_to_depth(p, classes, 4)
    assert "CHO.mee.set.tim" in labels4
    assert not any(lab.startswith("CHO.mee.set.tim.") for lab in labels4)
    # the aggregated mass equals the sum of the depth-5 leaves
    j = labels4.index("CHO.mee.set.tim")
    k1 = classes.index("CHO.mee.set.tim.fre")
    k2 = classes.index("CHO.mee.set.tim.tim")
    np.testing.assert_allclose(p4[:, j], p[:, k1] + p[:, k2])


def test_shallow_leaves_keep_their_code_at_depth4(tiny_model, leaf_dist):
    p, classes = leaf_dist
    _, labels4 = tiny_model.leaf_to_depth(p, classes, 4)
    assert "CHO.act" in labels4  # depth-2 leaf survives untouched
    assert "PAY.con.san" in labels4


def test_mass_is_conserved_at_every_depth(tiny_model, leaf_dist):
    p, classes = leaf_dist
    for depth in (1, 2, 3, 4):
        p_d, _ = tiny_model.leaf_to_depth(p, classes, depth)
        np.testing.assert_allclose(p_d.sum(axis=1), np.ones(p.shape[0]))


def test_depth_none_returns_leaves_untouched(tiny_model, leaf_dist):
    p, classes = leaf_dist
    p_out, labels = tiny_model.leaf_to_depth(p, classes, None)
    assert labels == classes
    np.testing.assert_allclose(p_out, p)
