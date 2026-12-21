# Memory.md — Living Progress Log

> Single source of truth for "where we are." Update this at the end of every coding session. When starting a new session (even in a new chat/tool), read this file first instead of re-scanning the whole codebase.

---

## Last Updated
21 December 2026 — Phases 3 and 4 verified on real artifacts (73 tests pass; local service -> verifier curl run gave valid=true, claim_holds=false for the high-risk financial sample). Phase 5 frontend written and tested in a sandbox (13 unit tests, production build OK); browser run on the real services pending.

## Project
Privacy-Preserving Medical/Financial Risk Prediction using ZKML. This is the **major project**; there is no minor project in this plan.

## Current Phase
**Phase 5 — React Frontend** (code written; real browser run and commit pending). Phases 1 to 4 are complete.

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

- Phase 2 step 1 done: `export_onnx.py` run on both domains. Float check: max logit difference 1.43e-06 vs PyTorch, 0 claim mismatches on the full test set (financial 98/150 and medical 71/116 records have claim = 1, matching the Phase 1 confusion matrices). 13 tests pass.
- Phase 2 step 2 code: `circuit/compile.py` (scale search on train+val, logrows from num_rows, shipped + test-only circuits, smoke proof, circuit_meta.json) and `tests/test_compile_synthetic.py` (synthetic model: compile, prove, verify, tamper rejection, altered-weights rejection). Passes in a sandbox with an insecure test SRS; the real `get_srs` download is untested.

- Phase 2 step 2 run for real (ezkl public SRS downloaded and validated): financial scales (input 4, param 20), logrows 12, smoke proof 1.58 s prove / 0.013 s verify / 26,878 bytes; medical scales (input 9, param 16), logrows 10, smoke proof 2.04 s / 0.017 s / 62,052 bytes. Scale search: financial needs param scale >= 18 (flips at 16); medical needs input scale >= 7 (flips at 6 and below). 15 tests pass. Informal timings only; benchmarks come in Phase 6.
- Phase 2 step 3 code: `circuit/compare_test_set.py` (tolerance 0.01 logit declared in advance; scores on the test-only circuit, decisions on the shipped circuit, 10-proof sample, report with every mismatch). Logic tested on a synthetic circuit including a negative control; the real run is pending.

- Phase 2 step 3 run for real. Financial: claim agreement 150/150, score max error 2.30e-03, 10 proofs verified. Medical: claim agreement 116/116, score max error 2.42e-03, 10 proofs verified. Tolerance 0.01 logit was declared in advance; scales were chosen on train+validation only. Reports: model/reports/circuit_report_<domain>.md. 16 tests pass.

- Phase 2 signed off: commit fd185a7, 18 tests pass, vk.key tracked and pk.key/kzg.srs/test-only circuits untracked (git-hygiene test patched to allow the two vk.key files).
- Phase 3 code: `client/infer_and_prove.py` (strict record validation, imputation + one-hot outside the proof, inline-JSON witness input, RAM-backed private temp dir deleted in `finally`, local self-verify, float-vs-circuit claim cross-check), `client/local_service.py` (127.0.0.1 only; loopback peer, Host and Origin checks, JSON-only 64 KB bodies, one proof at a time; GET /domains and POST /predict-and-prove), `client/make_sample_records.py`, `tests/test_local_service.py` (20 tests pass on a synthetic domain: real proof round trip, no record in logs or on disk, failures leak nothing, non-loopback and bad Origin refused, CORS, strict contract), `tests/test_phase3_done.py` (real artifacts).

- Phase 3 run on real artifacts: sample records generated (financial: low_risk, high_risk, borderline; medical: the same plus borderline_with_missing_values), CLI proved a medical sample in 3.19 s including startup, service proof 1.5 s, GET /domains shows no paths or keys, bad bodies get 400. The borderline samples are within about 0.002 of the threshold and still agree with the float model (financial -0.798 vs -0.800; medical -0.956 and -0.942 vs -0.944), but they would be fragile if scales were ever recompiled.
- Phase 4 code: `server/verifier.py` (loads only vk.key, settings.json, kzg.srs; derives the claim bit from the proof's single instance, which must be 0 or 1; public_output must equal the proof's own instances; EZKL exceptions become valid=false), `server/routes/verify.py` (the only route: POST /verify, exactly { domain, proof, public_output }, else 400), `server/app.py` (port 5002, `--host` option, CORS for the frontend origin only), `tests/test_verifier.py` (20 tests pass on two synthetic domains, with a verifier directory that holds no pk.key or model; includes tampered proof, tampered instance, lying public_output, cross-domain, altered weights, extra fields, garbage proofs, claim-fails-is-not-a-pass), `tests/test_phase4_done.py` (real artifacts, incl. an altered-weights circuit compiled under tests/circuits/<domain>/altered). The synthetic verifier tests take about 2.5 minutes.

- Phase 4 verified on real artifacts: 73 tests pass (verifier + real gate incl. altered-weights circuits under tests/circuits/<domain>/altered). Real end to end curl run: local service then verifier returned {claim: 'Credit risk is not below the threshold', claim_holds: false, valid: true} for the financial high_risk sample.
- Phase 5 code: `frontend/` (React 18 + Vite 5, plain fetch, hooks only). Fetches the schema from GET http://127.0.0.1:5001/domains; sends { domain, record } only to the local service; relays exactly { domain, proof, public_output } to http://127.0.0.1:5002/verify (src/api/verifier.js cannot see the record). Pipeline status (inference + proving share one state because they are one request), proof console, three result states, 'Local prover not reachable on this device' error with retry, verifier-unreachable retry without re-proving, inline validation, example loader (public dataset rows copied from client/sample_records by scripts/copy-samples.mjs). Vite dev port is fixed at 5173 (strictPort) to match the services' CORS origins. 13 vitest tests; tests/test_phase5_done.py checks structure/rules and runs them.

## In Progress
- Phase 5: unzip phase5.zip, `cd frontend && npm install`, run the three processes, complete the flow in the browser for both domains, run pytest, commit.
- Loose end from Phase 1: confirm the Pima CC0 licence on the Kaggle page and fix the last line of the medical report if it differs.

## Next Steps
1. Finish Phase 5 sign-off.
2. Phase 6: `benchmarks/run_benchmarks.py` measuring proof time, verification time and proof size across model sizes (variants under benchmarks/circuits/<domain>/<variant>/), EZKL scale settings and both domains. Variants must never touch circuit/<domain>/. Results (CSV/JSON + charts) only from real runs; never fabricate numbers. Note that circuit size here depends on logrows and the number of range-check columns, so report those too. Informal numbers so far: financial 1.5 s prove / 0.013 s verify / 26.9 KB; medical 2.0 s / 0.017 s / 62.1 KB.

## Key Decisions Made
- **Phase 2: option A.** Standardisation is folded into the first layer, so the circuit input is raw-unit numeric values (after imputation) plus one-hot columns. Imputation and one-hot encoding stay outside the proof. Fallback to option B only if decisions mismatch on the full test set.
- Circuit output: claim bit = 1 when logit < threshold logit (Less + Cast in ONNX). Test-only variant also outputs the score.
- ONNX is built with `onnx.helper` from the frozen weights (not `torch.onnx.export`), to avoid exporter version issues; a float check compares it with the PyTorch model.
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
- **EZKL error messages can contain private inputs** (a failed `prove()` echoed the witness). Never log or return `str(exception)` in the client or service; log only the exception class name.
- **`ezkl.prove()` returns a dict with only `instances` and a hex `proof`; that dict does NOT verify.** Read the proof FILE it writes (full format: protocol, instances, proof, hex_proof, split, pretty_public_inputs, timestamp, version) and send that as the `proof` payload. The proof file contains no private inputs (`pretty_public_inputs.inputs` is empty).
- `gen_witness` accepts the input as an inline JSON string (no input file). `prove` needs a witness FILE containing the private inputs, so it is written to /dev/shm (RAM-backed; override with ZK_TMPDIR) and deleted in a `finally`. On systems without /dev/shm it falls back to the system temp dir, briefly.
- Service contract: `public_output` = the proof's own `instances`. Frontend origin defaults to http://localhost:5173 and http://127.0.0.1:5173 (env ZK_FRONTEND_ORIGINS); service port 5001 (env ZK_LOCAL_PORT).
- Sample records come from rows of the public datasets (train+validation only). Pima features with missing values are `nullable` in the config (patched by hand; frozen artifacts unchanged).
- **EZKL 23.0.5 API (verified in a prototype):**
  - `PyRunArgs` defaults: input_visibility `public` (MUST set `private`), param_visibility `fixed` (keep), output_visibility `public`, input/param scale 7, logrows 17, check_mode `unsafe`.
  - Functions are synchronous except `get_srs`, which must run inside `asyncio.run(...)` and downloads from kzg.ezkl.xyz (needs network). `gen_srs` is for tests only (insecure).
  - `calibrate_settings` forces equal input/param scales and a claim-bit output hides score error, so set scales manually.
  - `prove()` returns the proof dict and writes proof.json; the claim is `proof["instances"][0][0]` as a 32-byte little-endian hex string ("01"+"00"*31 = claim holds, all zeros = fails); `pretty_public_inputs.rescaled_outputs` shows it as "1"/"0".
  - `verify()` RAISES RuntimeError ("constraint system is not satisfied") for a tampered instance or a proof from different weights, instead of returning False; the verifier must catch it and report valid=false. Pinning confirmed: with fixed params, a proof from altered weights fails under the real vk.
- **Quantisation (option A):** raw-unit inputs are large, weights tiny. The Less comparison overflows its decomposition range (base 16384, 2 legs) when input_scale + param_scale is above about 25, giving witness failures. Balanced scales of 7-13 gave 2-3% decision flips. Unbalanced scales (input 5-7, param 18-20) gave 0/300 mismatches in a synthetic prototype. Choose the pair on train+validation records and confirm on the full test set. Pima `diabetes_pedigree` may need input scale of at least 7.
- Use the smallest logrows that works (default 17 is oversized for logistic regression).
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
