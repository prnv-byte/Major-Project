# Accuracy report: Diabetes risk (Pima Indians Diabetes)

> Demonstration only. Not a medical diagnosis.

## Data and splits
- Rows: 768; high-risk (class 1): 268 (34.9%). Target: 1 = diabetes (high risk), 0 = no diabetes
- Split 70/15/15, stratified, seed 42: train 537, validation 115, test 116
- Excluded features: none
- Preprocessing: median imputation, standardisation, one-hot; fit on train + validation (test untouched)

## Missing values (zeros treated as missing, median-imputed from the fitting rows)

- glucose: 5 of 768
- blood_pressure: 35 of 768
- skin_thickness: 227 of 768
- insulin: 374 of 768
- bmi: 11 of 768

## Selection
- Method: **cv** (validation has 40 high-risk rows; CV is used below 50)
- Candidate scores (ROC AUC on out-of-fold predictions on train + validation):

| Candidate | AUC |
|---|---|
| logreg | 0.8309 |
| nn_8 | 0.8101 |
| nn_8_4 | 0.7998 |

- Selected: **logreg** (hidden layers: none, logistic regression), final model fit on train + validation (test untouched)
- Threshold policy: `{"method": "min_recall", "target": 0.8}`; frozen probability threshold: **0.28** (logit -0.9445)
- Claim: "risk below threshold" holds when probability < threshold.
- At the threshold on out-of-fold predictions on train + validation: accuracy 0.719, precision 0.568, recall 0.811

## Test-set results (computed once, after freezing)
| Metric | Value |
|---|---|
| Accuracy | 0.759 |
| Precision (high risk) | 0.644 |
| Recall (high risk) | 0.707 |
| F1 | 0.674 |
| ROC AUC | 0.856 |

Confusion matrix (test): TP 29, FP 16, TN 59, FN 12

## Notes
- The threshold is part of the circuit: changing it means recompiling, regenerating keys and rerunning tests and benchmarks for this domain.
- Test recall (0.707) is below the 0.80 target met on out-of-fold predictions (0.811). The test set has 41 high-risk cases, so recall has a 95% interval of roughly 0.55 to 0.82; the threshold was not retuned on test results. The test set was evaluated once.
- The threshold was chosen on out-of-fold predictions from models trained on 80% of train+validation, then applied to a model fit on all of train+validation. The effect is small but not zero.
- Insulin (374 of 768 missing) and skin thickness (227) are heavily missing and were median-imputed, which is a simplification.
- `age` is used as a feature; the population is restricted to women aged 21 or older.
- The data covers only women of Pima heritage aged 21 or older, so the model will not generalise to other populations.

## Data source and licence
- Dataset: Pima Indians Diabetes Database, 768 rows, 8 features plus outcome. Original owners: National Institute of Diabetes and Digestive and Kidney Diseases. Donor: Vincent Sigillito, Johns Hopkins University Applied Physics Laboratory (received 9 May 1990).
- Citation: Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proceedings of the Symposium on Computer Applications and Medical Care, pp. 261-265. IEEE Computer Society Press.
- Obtained as a CSV from a public GitHub mirror (jbrownlee/Datasets), which states no licence of its own.
- Licence: the original UCI listing is no longer available; the Kaggle copy (uciml/pima-indians-diabetes-database) is listed as CC0 (public domain). The public mirror used for download states no licence.
- Test recall (0.707) is below the 0.80 target met on out-of-fold predictions (0.811). The test set has 41 high-risk cases, so recall has a 95% interval of roughly 0.55 to 0.82; the threshold was not retuned on test results. The test set was evaluated once.
- The threshold was chosen on out-of-fold predictions from models trained on 80% of train+validation, then applied to a model fit on all of train+validation. The effect is small but not zero.
- Insulin (374 of 768 missing) and skin thickness (227) are heavily missing and were median-imputed, which is a simplification.
- `age` is used as a feature; the population is restricted to women aged 21 or older.
- The data covers only women of Pima heritage aged 21 or older, so the model will not generalise to other populations.

## Data source and licence
- Dataset: Pima Indians Diabetes Database, 768 rows, 8 features plus outcome. Original owners: National Institute of Diabetes and Digestive and Kidney Diseases. Donor: Vincent Sigillito, Johns Hopkins University Applied Physics Laboratory (received 9 May 1990).
- Citation: Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proceedings of the Symposium on Computer Applications and Medical Care, pp. 261-265. IEEE Computer Society Press.
- Obtained as a CSV from a public GitHub mirror (jbrownlee/Datasets), which states no licence of its own.
- Licence: the original UCI listing is no longer available; the Kaggle copy (uciml/pima-indians-diabetes-database) is listed as CC0 (public domain). The public mirror used for download states no licence.
