"""Fold-local preprocessing and fixed candidate specifications."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
DATA = Path(__file__).resolve().parents[1] / "data/german.data"
DIGEST = "b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871"
COLUMNS = """status duration credit_history purpose amount savings employment_duration
installment_rate personal_status_sex other_debtors present_residence property age
other_installment_plans housing number_credits job people_liable telephone foreign_worker
risk""".split()
EXCLUDED = ["personal_status_sex", "foreign_worker"]
CONTINUOUS = ["duration", "amount", "age"]


def load_data(path=DATA):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected German Credit file checksum")
    frame = pd.read_csv(path, sep=r"\s+", names=COLUMNS)
    target = frame.pop("risk").map({1: 0, 2: 1})
    if frame.isna().any().any() or target.value_counts().to_dict() != {0: 700, 1: 300}:
        raise ValueError("Invalid benchmark schema or labels")
    return frame.drop(columns=EXCLUDED), target


def evidence(groups, y):
    table = pd.DataFrame({"group": np.asarray(groups), "bad": np.asarray(y)})
    counts = table.groupby("group").bad.agg(["size", "sum"])
    good = counts["size"] - counts["sum"] + 0.5
    bad = counts["sum"] + 0.5
    g, b = good / good.sum(), bad / bad.sum()
    w = np.log(g / b)
    return w.to_dict(), float(((g - b) * w).sum())


class WoE(TransformerMixin, BaseEstimator):
    def __init__(self, min_iv=0.02, min_share=0.05):
        self.min_iv = min_iv
        self.min_share = min_share

    def _groups(self, x):
        rule = self.rules_[x.name]
        if x.name in CONTINUOUS:
            return np.searchsorted(rule, x, side="left")
        # Only known, infrequent levels belong to the pooled training bin.
        return x.map(rule).fillna("__unknown__")

    def fit(self, X, y):
        self.rules_, self.maps_, self.iv_ = {}, {}, {}
        for name, x in X.items():
            if name in CONTINUOUS:
                edges = np.unique(x.quantile(np.linspace(0, 1, 6)))
                self.rules_[name] = edges[1:-1]
            else:
                counts = x.value_counts(normalize=True)
                self.rules_[name] = {
                    k: str(k) if v >= self.min_share else "__rare__"
                    for k, v in counts.items()
                }
            self.maps_[name], self.iv_[name] = evidence(self._groups(x), y)
        self.selected_ = [k for k, v in self.iv_.items() if v >= self.min_iv]
        if not self.selected_:
            raise ValueError("No features passed the IV threshold")
        return self

    def transform(self, X):
        result = pd.DataFrame(index=X.index)
        for name in self.selected_:
            groups = pd.Series(self._groups(X[name]), index=X.index)
            result[name] = groups.map(self.maps_[name]).fillna(0.0)
        return result


def candidates(columns):
    categorical = [c for c in columns if c not in CONTINUOUS]
    prep = ColumnTransformer(
        [("levels", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough", sparse_threshold=0,
    )
    return {
        "WoE logistic": make_pipeline(WoE(), LogisticRegression(max_iter=1000)),
        "Boosting": make_pipeline(prep, HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=3, random_state=SEED,
        )),
    }
