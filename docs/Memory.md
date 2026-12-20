# Memory.md — Living Progress Log

> Single source of truth for "where we are." Update this at the end of every coding session. When starting a new session (even in a new chat/tool), read this file first instead of re-scanning the whole codebase.

---

## Last Updated
13 December 2026 — Phase 1 run for both domains; financial rerun twice with sensitive features excluded (final: `personal_status_sex`, `age`, `foreign_worker`); all 8 tests pass; ezkl installs. Phase 1 closes once the remaining items under "Before Phase 2" are done.

## Project
Privacy-Preserving Medical/Financial Risk Prediction using ZKML. This is the **major project**; there is no minor project in this plan.

## Current Phase
**Phase 1 — Project Setup, Data & Baseline Models** (run complete, final checks pending). Do not start Phase 2 until the "Before Phase 2" list is done.

## Completed
- Planning docs (PRD, Architecture, Rules, Phases, Design) written and reviewed three times (raw-data boundary, claim-only circuit, derived claim, model pinning, CV wording, test-circuit locations).
- **Phase 1 code:** `config/domains.json`, `model/data_prep.py` (loaders, 70/15/15 stratified split seed 42, JSON-serialisable preprocessor), `model/metrics.py`, `model/train.py`, `model/download_data.py`, `tests/test_phase1.py` (6 tests pass), `.gitignore`, `.env.example`.
- **Both domains frozen** (selection by 5-fold CV on train+val because validation had <50 high-risk rows: 45 financial, 40 medical):

| | Financial (German Credit) | Medical (Pima) |
|---|---|---|
| Rows / high-risk | 1000 / 300 (30.0%) | 768 / 268 (34.9%) |
| Split train/val/test | 700 / 150 / 150 | 537 / 115 / 116 |
| CV AUC logreg / nn_8 / nn_8_4 | 0.774 / 0.726 / 0.701 | 0.831 / 0.810 / 0.800 |
| Excluded features | personal_status_sex, age, foreign_worker | none |
| Selected model | logistic regression | logistic regression |
| Threshold policy | max F1 | min recall 0.80, best precision |
| Frozen threshold (prob / logit) | 0.31 / -0.8001 | 0.28 / -0.9445 |
| Out-of-fold acc / prec / recall | 0.716 / 0.520 / 0.698 | 0.719 / 0.568 / 0.811 |
| Test acc / prec / recall / F1 / AUC | 0.780 / 0.615 / 0.711 / 0.660 / 0.819 | 0.759 / 0.644 / 0.707 / 0.674 / 0.856 |
| Test confusion (TP FP TN FN) | 32 20 85 13 | 29 16 59 12 |

- Pima missing values (zeros as missing): glucose 5, blood_pressure 35, skin_thickness 227, insulin 374, bmi 11 (all of 768).
- Environment: Python 3.14.4 venv, torch 2.15.0 (CPU), numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, ezkl 23.0.5, onnx 1.23.2, onnxruntime 1.32.0 (all install and import on 3.14).
- Financial was run three times. Run 1, all features: threshold 0.27, test acc 0.760, recall 0.778, AUC 0.837. Run 2, without `personal_status_sex` and `age`: threshold 0.28, test acc 0.753, recall 0.733, AUC 0.822. Run 3 (FINAL, also without `foreign_worker`): numbers in the table. Exclusions were fairness decisions, not chosen for test performance; disclose all three runs. Frozen artifacts were regenerated; earlier financial values are void. The threshold moved 0.27 -> 0.28 -> 0.31 because the F1 curve is flat; test accuracy rising to 0.780 is noise, not an improvement.

## In Progress
- Phase 1 closing checks (see below).

## Before Phase 2 (open items)
Done: artifacts exist for both domains; 8 tests pass (incl. `test_frozen_artifacts.py`); ezkl/onnx/onnxruntime install on Python 3.14; sensitive-feature decision made (financial excludes `personal_status_sex`, `age`, `foreign_worker`); financial FINAL run done.
Remaining:
1. Name the remaining proxy features (employment_since, housing, job) in the financial fairness note.
2. Append reviewer notes to both accuracy reports (medical recall gap, CV threshold mismatch, financial two-run disclosure and fairness note, small-test-set intervals).
3. Licences looked up 13 Dec 2026 (append the data-source section to both reports): German Credit = CC BY 4.0 (UCI, Hofmann 1994, DOI 10.24432/C5NC77), file downloaded from UCI. Pima = original UCI entry no longer available; Kaggle copy `uciml/pima-indians-diabetes-database` reported as CC0 by a third-party listing (confirm on the Kaggle page); file used came from the jbrownlee GitHub mirror, which states no licence.
4. Update `Rules.md` and `Phases.md`: in CV mode the final preprocessing and model are fit on train + validation (test untouched).
5. Commit config, checkpoints, reports, code and tests (raw data and `.env` stay out; check `git status`).
6. Answer the Phase 2 design question: fold standardisation into the first layer's weights, or keep it outside the circuit.

## Next Steps
1. Close the list above.
2. Phase 2: read EZKL docs first (visibility option names for private input / fixed params / public output, SRS step, proof public-instances field). Then `model/export_onnx.py`, `circuit/compile.py`, the test-only score variant under `tests/circuits/<domain>/`, and the full-test-set comparison for both domains.

## Key Decisions Made
- Scope: major project, both domains core, built together. Domain config replaces a model registry. Out of scope: versioned registry, on-chain verifier.
- Two services: local service (`127.0.0.1`, handles raw records and proving) and verifier API (`/verify` only, accepts `{ domain, proof, public_output }`).
- Datasets: German Credit (Statlog); Pima Indians Diabetes (backup: Heart Disease, UCI Cleveland).
- Evaluation: 70/15/15 stratified split (seed 42); selection on validation, or 5-fold CV on train+val (preprocessing refit inside each fold) when validation has <50 high-risk rows; test reported once. `frozen.json` blocks reruns; `--force` means a new circuit.
- Candidates: logistic regression, NN(8), NN(8,4). Training: full-batch Adam, lr 0.01, weight decay 1e-3, 300 epochs, no early stopping.
- Final model in CV mode is fit on train + validation (deviation from "preprocessing on train only"; accepted, to be written into Rules/Phases).
- Convention: class 1 = high risk. Claim "risk below threshold" holds when probability < threshold, equivalently logit < threshold logit (so the circuit needs no sigmoid).
- Shipped circuit exposes only the claim bit. Model pinned via fixed/committed parameters (weights baked into `vk.key`); confirm EZKL option names.
- Verifier derives the claim from the verified proof; frontend fetches config from `GET /domains`.
- Both selected models are logistic regression, so circuits will be small.

## Known Gotchas / Things to Remember
- **The threshold is part of the circuit.** Changing it means recompiling, regenerating keys, rerunning tests and benchmarks for that domain.
- **Medical test recall (0.707) is below the 0.80 target** that the CV predictions met (0.811). The test split has only 41 high-risk cases, so recall is imprecise (roughly 0.55 to 0.82 at 95%). Do NOT retune the threshold on test results. If a higher-recall point is wanted, change the policy, rerun with `--force`, and treat the test numbers as a new run.
- **The financial test set was evaluated three times** (as features were excluded). The feature set is now final; do not rerun financial. Any further change is a new, disclosed run.
- **CV threshold mismatch:** the threshold was chosen on out-of-fold predictions from models trained on 80% of train+val, then applied to a model fit on 100%. Small, but state it in the report.
- **Preprocessing is outside the circuit.** The proof covers the model on the already-preprocessed vector, not that scaling, imputation or one-hot encoding was applied correctly to the raw record. Decide in Phase 2 whether to fold standardisation into the first layer's weights (exact for logistic regression) and document this limitation either way (ask before changing Architecture.md).
- Pima insulin is 49% missing and skin_thickness 30%; median imputation is a simplification. The form in Phase 5 must handle missing values.
- German Credit categorical codes (A11, A12, ...) have placeholder labels in the schema; real labels needed in Phase 5. UCI's South German Credit page says the Statlog coding information has severe errors, so check the code meanings against Grömping (2019) before labelling the form. The dataset's original cost matrix (a bad loan approved costs more than a good loan refused) is not used; the threshold maximises F1.
- Verification needs three files per domain: `vk.key`, `settings.json`, SRS. The verifier never needs `pk.key` or the model.
- Benchmark variants live in `benchmarks/circuits/`; test-only circuits in `tests/circuits/<domain>/`; never in `circuit/<domain>/`.
- Keep models small; keep domain details in the config; test the cross-domain proof case.
- The demo runs the frontend and local service on the same machine so the browser can reach `127.0.0.1`.
- Limitations for the report: a proof does not show the input is genuine; Pima covers only women of Pima heritage aged 21+, so the medical model will not generalise; German Credit is small (1,000 rows) and includes sensitive attributes; small test splits give wide confidence intervals; quantization can flip decisions near the threshold.

## File Map
Phase 1 files exist: `config/`, `model/` (`data_prep.py`, `metrics.py`, `train.py`, `download_data.py`, `checkpoints/`, `reports/`, `data/`), `tests/test_phase1.py`, `tests/test_frozen_artifacts.py`. Everything else (`circuit/`, `client/`, `server/`, `frontend/`, `benchmarks/`) is still empty. Target layout is in `Architecture.md`.

---

### How to use this file
- At the **start** of a session: read this file top to bottom before touching code.
- At the **end** of a session: update "Last Updated," move finished items from "In Progress" to "Completed," refresh "Next Steps."
- If a decision contradicts `Architecture.md` or `Rules.md`, note it here **and** update that doc. Don't let them drift out of sync.
