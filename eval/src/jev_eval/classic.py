"""Baseline: TF-IDF features + logistic regression trained on the train split.

The honest bar for any model: cheap, supervised on the same labels, and calibrated
by its log-loss objective. Applies to items whose option sets match the training
set (e.g. a fixed label set such as remind-me memory types). Needs the `classic` extra.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from jev_eval.metrics import Vec
from jev_eval.schema import Item


class TfidfLogreg:
    """Fit once on train items; predicts a distribution over the shared option set."""

    name = "tfidf-logreg"

    def __init__(self, train: Sequence[Item], c: float = 4.0) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        if not train:
            raise ValueError("TfidfLogreg needs training items")
        self._options = train[0].options
        if any(i.options != self._options for i in train):
            raise ValueError("TfidfLogreg needs every training item to share one option set")
        self._vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        x = self._vec.fit_transform([i.state for i in train])
        y = np.array([i.label for i in train])
        self._clf = LogisticRegression(C=c, max_iter=2000).fit(x, y)

    def predict(self, item: Item) -> Vec:
        if set(item.options) != set(self._options):
            raise ValueError(f"{item.id}: options differ from the training option set")
        p_train_order = np.zeros(len(self._options))
        p_train_order[self._clf.classes_] = self._clf.predict_proba(self._vec.transform([item.state]))[0]
        index = {opt: i for i, opt in enumerate(self._options)}
        return np.array([p_train_order[index[o]] for o in item.options])
