import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from credit_risk.model import EXCLUDED, WoE, candidates, evidence, load_data
from credit_risk.__main__ import metrics, psi, run, score, validate


class PipelineTests(unittest.TestCase):
    def test_source_and_exclusions(self):
        X, y = load_data()
        self.assertEqual(X.shape, (1000, 18))
        self.assertEqual(y.sum(), 300)
        self.assertFalse(set(X) & set(EXCLUDED + ["risk", "bad"]))
        self.assertEqual(y.iloc[:3].tolist(), [0, 1, 0])

    def test_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "changed"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_data(path)

    def test_normalized_smoothing(self):
        w, iv = evidence(["a", "a", "b"], [0, 0, 1])
        self.assertAlmostEqual(w["a"], np.log((2.5 / 3) / (.5 / 2)))
        self.assertGreater(iv, 0)

    def test_unknown_rare_and_extreme(self):
        X = pd.DataFrame({"status": ["a"] * 9 + ["b"], "age": range(10)})
        enc = WoE(min_iv=0, min_share=.2).fit(X, [0] * 6 + [1] * 4)
        z = enc.transform(pd.DataFrame({"status": ["b", "c"], "age": [-5, 120]}))
        self.assertLess(z.status.iloc[0], 0)
        self.assertEqual(z.status.iloc[1], 0)
        self.assertTrue(np.isfinite(z).all().all())
        self.assertGreater(z.age.iloc[0], z.age.iloc[1])

    def test_fold_isolation(self):
        X, y = load_data()
        folds = list(StratifiedKFold(3).split(X, y))
        model = candidates(X.columns)["WoE logistic"]
        p, _ = validate(model, X, y, folds)
        changed = y.copy()
        idx = folds[0][1]
        changed.iloc[idx] = 1 - changed.iloc[idx]
        other, _ = validate(model, X, changed, folds)
        np.testing.assert_allclose(p[idx], other[idx])

    def test_scoring(self):
        np.testing.assert_allclose(score([1 / 51, 1 / 101]), [600, 620])
        self.assertTrue(np.isfinite(score([0, 1])).all())
        self.assertEqual(metrics([0, 1], [.2, .8])["ks"], 1)

    def test_psi(self):
        self.assertEqual(psi(range(100), range(100)), 0)
        self.assertGreater(psi(range(100), range(100, 200)), 0)
        self.assertTrue(np.isfinite(psi([1] * 10, [2] * 10)))

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder, threadpool_limits(limits=1):
            out = Path(folder)
            run(out)
            report = json.loads((out / "metrics.json").read_text())
            rows = pd.read_csv(out / "holdout.csv")
            self.assertEqual(rows.row.nunique(), 300)
            self.assertEqual(rows.bad.sum(), 90)
            for name, result in report["models"].items():
                self.assertEqual(len(result["folds"]), 5)
                self.assertAlmostEqual(roc_auc_score(rows.bad, rows[name]),
                                       result["holdout"]["auc"])
            for name in ["validation", "scores"]:
                self.assertGreater((out / f"{name}.png").stat().st_size, 1000)
