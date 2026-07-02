"""Paso2Baseline: TF-IDF + logistic regression per task, soft 2-level fusion.

Four classifiers share one feature matrix:

* TYPE      — multinomial LR, 7 classes (rows with valid type);
* TAXON     — multinomial LR over the terminal leaves observed in training;
* has_link  — binary LR;
* link_typ  — one-vs-rest LR over the 5 canonical link tokens (rows with link).

Inference fuses TYPE into the leaf distribution instead of hard-cascading:
``P'(leaf) ∝ P_taxon(leaf) × P_type(branch(leaf))`` — the level-1 model guides
the deep one through probabilities, with no irreversible decision. Every
reported depth derives from this single fused distribution via
``Taxonomy.rollup``, so depths are consistent by construction.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from .features import Paso2Features
from .link_typ import CANONICAL_LINK_TYPES
from .taxonomy import Taxonomy


def _lr(**kw) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, class_weight="balanced", **kw)


class Paso2Baseline:
    def __init__(self, taxonomy: Taxonomy):
        self.taxonomy = taxonomy
        self.features = Paso2Features()
        self.clf_type = _lr()
        self.clf_taxon = _lr()
        self.clf_link = _lr()
        self.clf_link_typ = OneVsRestClassifier(_lr())
        self.link_mlb = MultiLabelBinarizer(classes=CANONICAL_LINK_TYPES)
        self.meta: dict = {}

    # ── training ──────────────────────────────────────────────────
    def fit(self, df: pd.DataFrame) -> "Paso2Baseline":
        X = self.features.fit_transform(df)

        m_type = df["type_target"].notna().to_numpy()
        self.clf_type.fit(X[m_type], df.loc[m_type, "type_target"])

        m_tax = (df["taxon_resolution"] == "terminal").to_numpy()
        self.clf_taxon.fit(X[m_tax], df.loc[m_tax, "taxon_primary"])

        y_link = df["has_link"].astype(bool).to_numpy()
        self.clf_link.fit(X, y_link)

        m_lt = y_link & (df["link_tokens"].fillna("") != "").to_numpy()
        tokens = [t.split(";") for t in df.loc[m_lt, "link_tokens"]]
        Y = self.link_mlb.fit_transform(tokens)
        self.clf_link_typ.fit(X[m_lt], Y)

        self.meta = {
            "n_rows": int(len(df)),
            "n_type_rows": int(m_type.sum()),
            "n_taxon_rows": int(m_tax.sum()),
            "n_link_typ_rows": int(m_lt.sum()),
            "type_classes": list(self.clf_type.classes_),
            "taxon_classes": list(self.clf_taxon.classes_),
            "taxonomy_version": self.taxonomy.version,
        }
        return self

    # ── inference ─────────────────────────────────────────────────
    def predict_proba(self, df: pd.DataFrame, fuse_type: bool = True) -> dict:
        """All task probabilities for `df` rows.

        Returns dict with: type_probs (n,7) + type_classes, leaf_probs (n,L)
        + leaf_classes (fused with TYPE unless fuse_type=False),
        has_link_prob (n,), link_typ_probs (n,5) + link_typ_classes.
        """
        X = self.features.transform(df)
        p_type = self.clf_type.predict_proba(X)
        p_leaf = self.clf_taxon.predict_proba(X)

        if fuse_type:
            type_idx = {c: i for i, c in enumerate(self.clf_type.classes_)}
            branch = np.array([type_idx[Taxonomy.type_of(c)]
                               for c in self.clf_taxon.classes_])
            p_leaf = p_leaf * p_type[:, branch]
            denom = p_leaf.sum(axis=1, keepdims=True)
            denom[denom == 0] = 1.0
            p_leaf = p_leaf / denom

        return {
            "type_probs": p_type,
            "type_classes": list(self.clf_type.classes_),
            "leaf_probs": p_leaf,
            "leaf_classes": list(self.clf_taxon.classes_),
            "has_link_prob": self.clf_link.predict_proba(X)[:, 1],
            "link_typ_probs": self.clf_link_typ.predict_proba(X),
            "link_typ_classes": list(self.link_mlb.classes_),
        }

    def leaf_to_depth(self, p_leaf: np.ndarray, leaf_classes: list[str],
                      depth: int | None) -> tuple[np.ndarray, list[str]]:
        """Roll the leaf prob matrix up to `depth` (None = leaves as-is)."""
        if depth is None or depth >= self.taxonomy.max_depth():
            return p_leaf, list(leaf_classes)
        groups: dict[str, list[int]] = {}
        for j, code in enumerate(leaf_classes):
            groups.setdefault(Taxonomy.truncate(code, depth), []).append(j)
        labels = sorted(groups)
        out = np.zeros((p_leaf.shape[0], len(labels)))
        for k, lab in enumerate(labels):
            out[:, k] = p_leaf[:, groups[lab]].sum(axis=1)
        return out, labels

    # ── persistence ───────────────────────────────────────────────
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "paso2_baseline.joblib")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Paso2Baseline":
        return joblib.load(Path(path) / "paso2_baseline.joblib")
