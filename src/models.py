"""Model and preprocessing builders shared by Q1, Q2, Q4 and Q5.

Every estimator is a scikit-learn Pipeline whose preprocessing is fitted only on
the data passed to ``fit`` (a training partition or a training CV fold), so the
same objects can be cross-validated without leakage.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer,
                                   OneHotEncoder, OrdinalEncoder, StandardScaler)

from .common import ADULT_CATEGORICAL, ADULT_NUMERIC, MISSING_TOKEN, SEED


# ---------------------------------------------------------------------------
# Preprocessors
# ---------------------------------------------------------------------------
def make_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """One-hot representation used by LR, k-NN and the tree models.

    numeric     : median imputation (+ standardisation when scale_numeric)
    categorical : constant 'Missing' imputation + one-hot (unknown -> all zeros)
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [("impute", SimpleImputer(strategy="constant", fill_value=MISSING_TOKEN)),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    return ColumnTransformer([("num", Pipeline(num_steps), ADULT_NUMERIC),
                              ("cat", Pipeline(cat_steps), ADULT_CATEGORICAL)])


def shift_by_one(X):
    """Map OrdinalEncoder's unknown code -1 to 0 so that CategoricalNB receives
    non-negative codes: 0 = 'unseen at training time', 1..k = training levels."""
    return np.asarray(X, dtype=float) + 1.0


ZERO_INFLATED = ["capital_gain", "capital_loss"]           # >90% exact zeros
DENSE_NUMERIC = [c for c in ADULT_NUMERIC if c not in ZERO_INFLATED]


class ZeroAwareQuantileBinner(BaseEstimator, TransformerMixin):
    """Discretise zero-inflated, non-negative features.

    code 0      : value == 0
    codes 1..k  : quantile bins learned from the *positive* training values only

    Ordinary quantile binning fails for such features: when >90% of the values are
    exactly 0, all requested quantile edges coincide and the feature collapses into
    a single bin, i.e. the information is lost.
    """

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.edges_ = []
        for j in range(X.shape[1]):
            pos = X[X[:, j] > 0, j]
            inner = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            self.edges_.append(np.unique(np.quantile(pos, inner)) if len(pos) else np.array([]))
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        out = np.zeros_like(X)
        for j, edges in enumerate(self.edges_):
            pos = X[:, j] > 0
            out[pos, j] = 1 + np.searchsorted(edges, X[pos, j], side="right")
        return out


def make_nb_preprocessor(n_bins: int = 10, zero_aware: bool = True) -> ColumnTransformer:
    """Discrete representation for CategoricalNB.

    age, education_num, hours_per_week : median imputation -> ``n_bins`` quantile bins
    capital_gain, capital_loss         : zero-aware quantile bins (zero_aware=True) or plain
                                         quantile bins (zero_aware=False, collapses to 1 bin)
    categorical                        : 'Missing' imputation -> ordinal codes, unseen -> 0
    Output column order: DENSE_NUMERIC + ZERO_INFLATED + ADULT_CATEGORICAL.
    """
    def quantile_bins():
        return KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                quantile_method="averaged_inverted_cdf")
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("bin", quantile_bins())])
    cap = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("bin", ZeroAwareQuantileBinner(n_bins=n_bins) if zero_aware else quantile_bins())])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=MISSING_TOKEN)),
                    ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                    ("shift", FunctionTransformer(shift_by_one))])
    return ColumnTransformer([("num", num, DENSE_NUMERIC), ("cap", cap, ZERO_INFLATED),
                              ("cat", cat, ADULT_CATEGORICAL)])


# ---------------------------------------------------------------------------
# Classifiers used in Q2
# ---------------------------------------------------------------------------
def make_logreg(C: float = 1.0, class_weight=None) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(scale_numeric=True)),
                     ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000,
                                                random_state=SEED))])


def make_catnb(alpha: float = 1.0, n_bins: int = 10, zero_aware: bool = True) -> Pipeline:
    return Pipeline([("prep", make_nb_preprocessor(n_bins=n_bins, zero_aware=zero_aware)),
                     ("clf", CategoricalNB(alpha=alpha))])


def make_knn(n_neighbors: int = 15, weights: str = "uniform") -> Pipeline:
    return Pipeline([("prep", make_preprocessor(scale_numeric=True)),
                     ("clf", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights,
                                                  algorithm="brute", n_jobs=-1))])


# ---------------------------------------------------------------------------
# Tree-based classifiers used in Q4 (and Q5)
# ---------------------------------------------------------------------------
# Trees split on thresholds, which are invariant to monotone rescaling, so the numeric
# features are only imputed (not standardised); nominal features are one-hot encoded.
def make_tree(**params) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(scale_numeric=False)),
                     ("clf", DecisionTreeClassifier(random_state=SEED, **params))])


def make_rf(n_estimators: int = 300, **params) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(scale_numeric=False)),
                     ("clf", RandomForestClassifier(n_estimators=n_estimators, random_state=SEED,
                                                    n_jobs=-1, **params))])


def make_ada(n_estimators: int = 200, learning_rate: float = 1.0, base_depth: int = 1) -> Pipeline:
    base = DecisionTreeClassifier(max_depth=base_depth, random_state=SEED)
    return Pipeline([("prep", make_preprocessor(scale_numeric=False)),
                     ("clf", AdaBoostClassifier(estimator=base, n_estimators=n_estimators,
                                                learning_rate=learning_rate, random_state=SEED))])


def make_gb(n_estimators: int = 200, learning_rate: float = 0.1, max_depth: int = 3, **params) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(scale_numeric=False)),
                     ("clf", GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                                                        max_depth=max_depth, random_state=SEED, **params))])


# ---------------------------------------------------------------------------
# Training-only random oversampling (class-imbalance intervention)
# ---------------------------------------------------------------------------
class RandomOversampleClassifier(BaseEstimator, ClassifierMixin):
    """Wrap any classifier and duplicate minority-class rows *inside fit only*.

    Because resampling happens in ``fit``, cross-validation resamples each
    training fold separately and validation/test rows are never duplicated.
    """

    def __init__(self, estimator=None, random_state: int = SEED):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        y = np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)
        target = counts.max()
        idx = [np.arange(len(y))]
        for c, n in zip(classes, counts):
            if n < target:
                pool = np.flatnonzero(y == c)
                idx.append(rng.choice(pool, size=target - n, replace=True))
        idx = np.concatenate(idx)
        Xr = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.estimator_ = clone(self.estimator).fit(Xr, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
