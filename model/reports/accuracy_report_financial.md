# Accuracy report: Credit risk (German Credit (Statlog))

> Demonstration only. Not a credit decision.

## Data and splits
- Rows: 1000; high-risk (class 1): 300 (30.0%). Target: 1 = bad credit risk (high risk), 0 = good
- Split 70/15/15, stratified, seed 42: train 700, validation 150, test 150
- Excluded features: ['personal_status_sex', 'age', 'foreign_worker']
- Preprocessing: median imputation, standardisation, one-hot; fit on train + validation (test untouched)

## Selection
- Method: **cv** (validation has 45 high-risk rows; CV is used below 50)
- Candidate scores (ROC AUC on out-of-fold predictions on train + validation):

| Candidate | AUC |
|---|---|
| logreg | 0.7743 |
| nn_8 | 0.7261 |
| nn_8_4 | 0.7010 |

- Selected: **logreg** (hidden layers: none, logistic regression), final model fit on train + validation (test untouched)
- Threshold policy: `{"method": "max_f1"}`; frozen probability threshold: **0.31** (logit -0.8001)
- Claim: "risk below threshold" holds when probability < threshold.
- At the threshold on out-of-fold predictions on train + validation: accuracy 0.716, precision 0.520, recall 0.698

## Test-set results (computed once, after freezing)
| Metric | Value |
|---|---|
| Accuracy | 0.780 |
| Precision (high risk) | 0.615 |
| Recall (high risk) | 0.711 |
| F1 | 0.660 |
| ROC AUC | 0.819 |

Confusion matrix (test): TP 32, FP 20, TN 85, FN 13

## Notes
- The threshold is part of the circuit: changing it means recompiling, regenerating keys and rerunning tests and benchmarks for this domain.
- Fairness: `personal_status_sex`, `age` and `foreign_worker` were excluded for fairness reasons, in steps. Run 1 (all features): threshold 0.27, test accuracy 0.760, recall 0.778, AUC 0.837. Run 2 (without `personal_status_sex` and `age`): threshold 0.28, test accuracy 0.753, recall 0.733, AUC 0.822. Run 3 (this report) also drops `foreign_worker`. The exclusions were not chosen for test performance, but the test set was evaluated three times; the numbers above are from the final configuration. Proxy features (employment_since, housing, job) remain.
- The threshold moved between runs (0.27, 0.28, 0.31) because the F1 curve is flat near its peak; it should not be read as precisely tuned. The change in test accuracy across runs is within noise on 150 rows.
- The threshold was chosen on out-of-fold predictions from models trained on 80% of train+validation, then applied to a model fit on all of train+validation. The effect is small but not zero.
- The test set has 45 high-risk cases, so test recall (0.711) has a 95% interval of roughly 0.57 to 0.82.
- The dataset documentation suggests a cost matrix in which classing a bad applicant as good costs five times the reverse. It is not used here; the threshold maximises F1.

## Data source and licence
- Dataset: Statlog (German Credit Data), 1,000 rows, 20 attributes. Hofmann, H. (1994). UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77
- Obtained as `german.data` from the UCI archive.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI dataset page (checked 13 December 2026).
- Known issue: the dataset is from the 1970s, and UCI's South German Credit page notes that the original Statlog coding information contains errors. Category labels must be checked against that correction before use.
