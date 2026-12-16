# Credit risk modeling

A reproducible comparison of a Weight of Evidence (WoE) logistic scorecard and histogram gradient boosting on 1,000 German Credit records. The target is the historical **bad risk** label. The data provide no defined default horizon, so these estimates cannot be interpreted as validated one-year default probabilities.

## Reproduce the experiment

From the repository root with Python 3.13, run the following commands on macOS or Linux.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m credit_risk
```

On Windows use `py -3.13 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. Once dependencies are installed, training runs offline. The last command overwrites the four files in [reports](reports/) and prints the metrics as JSON. GitHub Actions runs the tests and experiment on Ubuntu and uploads the regenerated reports. Small numerical differences across platforms are possible.

## Results

The development sample contains 700 records. The stratified holdout contains 210 good and 90 bad risks. CV shows the mean and sample standard deviation of five fold AUCs. Higher AUC, Gini and KS indicate better separation. Lower Brier scores indicate smaller squared probability errors.

| Model | CV ROC AUC | Holdout ROC AUC | Gini | KS | Brier |
|---|---:|---:|---:|---:|---:|
| WoE logistic | 0.759 ± 0.028 | 0.794 | 0.588 | 0.470 | 0.161 |
| Histogram boosting | 0.758 ± 0.038 | 0.778 | 0.555 | 0.457 | 0.168 |

Both models beat the constant development prevalence prediction of 0.30 on holdout Brier score (0.210). Logistic regression ranked cases slightly better on this split. The mean CV AUCs differ by just 0.001. This small benchmark cannot establish a reliable winner. The logistic model was designated for scoring in advance because its log odds decompose into feature contributions.

![Holdout ROC curves and observed bad fractions in five predicted-risk groups](reports/validation.png)

[Full metrics](reports/metrics.json) include individual folds, information values, fitted coefficients, stability statistics and threshold scenarios. [Holdout predictions](reports/holdout.csv) include one-based source row numbers, labels, both risk estimates and logistic scores.

## Validation design

1. **Split before fitting.** Seed 42 fixes the stratified 70/30 split and shuffled five-fold development partitions. Both candidates exclude personal status/sex and foreign worker status before fitting. Age is retained. Other fields may act as proxies, and no fairness claim follows from these exclusions.
2. **Fit transformations inside each fold.** The [WoE transformer](credit_risk/model.py) learns quintile boundaries for duration, amount and age. Other fields are categorical. Levels below 5% are pooled. Unseen levels map to zero WoE. Each class distribution adds 0.5 per observed bin and normalizes by its own smoothed total. WoE is the log good-to-bad share ratio. Information value (IV) sums the share differences times WoE. Only fields with IV ≥ 0.02 enter logistic regression. Coefficient signs are reported without post-hoc deletion. No monotonicity constraint is imposed.
3. **Compare fixed models.** Boosting uses fold-specific one-hot encoding and raw continuous values. Both models use identical folds. The [experiment](credit_risk/__main__.py) refits each on all development rows. The holdout is reserved for reporting. Gini equals twice AUC minus one. KS is the maximum absolute difference between true and false positive rates.
4. **Freeze score scenarios.** For predicted bad probability p, points equal `600 + 20 × log2((1 − p) / (50 × p))`. At 600 points the estimated good-to-bad odds are 50 to 1. Each additional 20 points doubles those odds. Cutoffs come from the 10th through 50th percentiles of out-of-fold development scores. For example, the 30th percentile (497.37 points, rounded) retained 212 of 300 holdout rows, including 38 bad labels (17.9%). These scenarios illustrate trade-offs without optimizing a lending policy.

![Holdout score distributions using common bins](reports/scores.png)

The score population stability index (PSI) was 0.0106. The reference uses fitted development scores and the comparison uses holdout scores. PSI uses reference deciles, midpoint splits for low-cardinality WoE values and a 0.5 count adjustment. A random split cannot measure temporal drift. The original notebook already examined this dataset, so the holdout is an internal benchmark. Independent, dated validation and calibration checks would be needed before any operational use.

## Data and provenance

Hans Hofmann (1994), [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The unmodified [german.data](data/german.data) comes from the [UCI archive](https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip). The loader checks its SHA-256 digest and maps class 1 to good (0) and class 2 to bad (1).

The [original Russian notebook](notebooks/credit_scoring_german.ipynb) is preserved byte for byte as historical context. Its external CSV uses different category labels and target coding. A row-wise comparison confirmed matching numeric values, one-to-one category mappings and identical outcomes after recoding. The Python package supersedes the notebook's pre-CV target encoding, unequal feature exclusions and test-derived thresholds. Running the notebook is unnecessary.
