"""Run the complete experiment from the repository root."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from .model import DIGEST, SEED, candidates, load_data


def score(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return 600 + 20 * np.log2((1 - p) / (50 * p))


def psi(reference, sample):
    cuts = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))[1:-1]
    levels = np.unique(reference)
    if len(levels) <= 10:
        cuts = (levels[1:] + levels[:-1]) / 2
    edges = np.r_[-np.inf, cuts, np.inf]

    def shares(values):
        counts = np.histogram(values, edges)[0] + 0.5
        return counts / counts.sum()

    a, b = shares(reference), shares(sample)
    return float(((a - b) * np.log(a / b)).sum())


def metrics(y, p):
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    return dict(auc=float(auc), gini=float(2 * auc - 1),
                ks=float(np.max(abs(tpr - fpr))), brier=float(brier_score_loss(y, p)))


def validate(model, X, y, folds):
    oof = np.full(len(y), np.nan)
    results = []
    for train, valid in folds:
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        oof[valid] = fitted.predict_proba(X.iloc[valid])[:, 1]
        results.append(metrics(y.iloc[valid], oof[valid]))
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete out-of-fold predictions")
    return oof, results


def plot(out, y, predictions, scores):
    colors = ["#006c70", "#b74721"]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, title in zip(axes, ["ROC curve", "Calibration by quintile"]):
        ax.plot([0, 1], [0, 1], "--", color="#a2acb8", lw=1)
        ax.set(title=title, xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    for (name, p), color in zip(predictions.items(), colors):
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=color, label=f"{name}  {roc_auc_score(y, p):.3f}")
        rate, mean = calibration_curve(y, p, n_bins=5, strategy="quantile")
        axes[1].plot(mean, rate, "o-", color=color, label=name)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(xlabel="Mean predicted risk", ylabel="Observed bad fraction")
    for ax in axes:
        ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "validation.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    bins = np.histogram_bin_edges(scores, bins=20)
    for label, color, name in zip([0, 1], colors, ["Good", "Bad"]):
        ax.hist(scores[y == label], bins=bins, color=color, alpha=.75, label=name)
    ax.set(title="WoE logistic scores on the holdout", xlabel="Points (higher is safer)",
           ylabel="Records")
    ax.legend(frameon=False)
    fig.savefig(out / "scores.png", dpi=160)
    plt.close(fig)


def run(out=Path("reports")):
    out.mkdir(parents=True, exist_ok=True)
    X, y = load_data()
    dev, test, yd, yt = train_test_split(X, y, test_size=.3, stratify=y, random_state=SEED)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(dev, yd))
    models = candidates(dev.columns)
    report = dict(seed=SEED, sha256=DIGEST, development=len(dev), holdout=len(test),
                  models={})
    for name, model in models.items():
        oof, rows = validate(model, dev, yd, folds)
        auc = [r["auc"] for r in rows]
        report["models"][name] = dict(folds=rows, cv_auc_mean=float(np.mean(auc)),
                                      cv_auc_sd=float(np.std(auc, ddof=1)))
        if name == "WoE logistic":
            cutoffs = np.quantile(score(oof), [.1, .2, .3, .4, .5])
        model.fit(dev, yd)

    predictions = {}
    for name, model in models.items():
        predictions[name] = model.predict_proba(test)[:, 1]
        report["models"][name]["holdout"] = metrics(yt, predictions[name])

    woe, logistic = models["WoE logistic"]
    coefs = dict(zip(woe.selected_, logistic.coef_[0]))
    report["iv"] = woe.iv_
    report["coefficients"] = coefs
    scores = score(predictions["WoE logistic"])
    reference = score(models["WoE logistic"].predict_proba(dev)[:, 1])
    report["score_psi"] = psi(reference, scores)
    train_w, test_w = woe.transform(dev), woe.transform(test)
    report["feature_psi"] = {c: psi(train_w[c], test_w[c]) for c in woe.selected_}
    report["scenarios"] = []
    for q, cutoff in enumerate(cutoffs, 1):
        mask = scores >= cutoff
        report["scenarios"].append(dict(oof_quantile=q / 10, cutoff=float(cutoff),
                                        retained=int(mask.sum()), bad=int(yt[mask].sum())))
    pd.DataFrame({"row": test.index + 1, "bad": yt, **predictions,
                  "points": scores}).to_csv(out / "holdout.csv", index=False)
    plot(out, yt, predictions, scores)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(run(), indent=2))
