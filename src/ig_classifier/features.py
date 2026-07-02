"""Baseline feature matrix with train/predict parity.

The SAME transformer runs on the training dataset (aim_text=specific_aim,
context_text=sentence) and on exploded Paso 1 rows (aim_text=candidate
fragment, context_text=segment_text). Components:

* TF-IDF word 1-2grams over aim_text (the AIM phrase itself);
* TF-IDF char_wb 2-5grams over aim_text — robust to es/en mixing and the
  base's typos;
* TF-IDF word 1-2grams over context_text (sentence/segment);
* one-hot of the lexicon-suggested verb TYPE (weak signal, legacy lesson 3);
* has_deontic boolean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from .targets import TYPES

_VERB_TYPE_CATS = list(TYPES) + ["none"]


class Paso2Features:
    """fit/transform over a DataFrame with columns
    aim_text, context_text, verb_type_lexicon, has_deontic."""

    def __init__(self) -> None:
        self.aim_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.aim_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                        min_df=2, sublinear_tf=True)
        self.ctx_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                        sublinear_tf=True, max_features=60000)

    @staticmethod
    def _texts(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        return (df["aim_text"].fillna("").astype(str),
                df["context_text"].fillna("").astype(str))

    @staticmethod
    def _dense_block(df: pd.DataFrame) -> sp.csr_matrix:
        verb_oh = np.zeros((len(df), len(_VERB_TYPE_CATS)), dtype=np.float64)
        cats = df["verb_type_lexicon"].fillna("none").astype(str).tolist()
        for i, c in enumerate(cats):
            verb_oh[i, _VERB_TYPE_CATS.index(c) if c in _VERB_TYPE_CATS else -1] = 1.0
        deontic = df["has_deontic"].fillna(False).astype(float).to_numpy().reshape(-1, 1)
        return sp.csr_matrix(np.hstack([verb_oh, deontic]))

    def fit_transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        aim, ctx = self._texts(df)
        blocks = [
            self.aim_word.fit_transform(aim),
            self.aim_char.fit_transform(aim),
            self.ctx_word.fit_transform(ctx),
            self._dense_block(df),
        ]
        return sp.hstack(blocks, format="csr")

    def transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        aim, ctx = self._texts(df)
        blocks = [
            self.aim_word.transform(aim),
            self.aim_char.transform(aim),
            self.ctx_word.transform(ctx),
            self._dense_block(df),
        ]
        return sp.hstack(blocks, format="csr")
