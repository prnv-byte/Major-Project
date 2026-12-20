# Phases.md — Build Plan

This is the **major project**, built from scratch for **both domains** (financial and medical) on one shared pipeline. Each phase should be fully working and tested, for both domains, before moving to the next. Don't let the AI jump ahead to a later phase's work.

## Phase 1 — Project Setup, Data & Baseline Models
- Create the folder scaffold and the domain config (`config/domains.json`) with a first entry per domain.
- Financial: load and clean German Credit (Statlog). Encode categorical features.
- Medical: load and clean Pima Indians Diabetes. Treat zeros in glucose, blood pressure, skin thickness, insulin and BMI as missing values and handle them explicitly.
- **Split each dataset into train / validation / test (70/15/15, stratified, seed 42).** Fit all preprocessing (scalers, encoders, imputation) on the training split only. The test set is not touched until the final report.
- Train a baseline logistic regression in PyTorch and a small feed-forward NN for each domain, on the train split.
- **Choose the model and the threshold on the validation split** (medical threshold chosen with recall in mind). If a validation split is too small for a stable threshold (likely for Pima), use stratified k-fold cross-validation on train + validation instead, refitting all preprocessing inside each fold (otherwise the CV estimate leaks). The test set stays untouched either way. In CV mode the final preprocessing and model are fit on train + validation together, and the threshold comes from the out-of-fold predictions.
- **Freeze the model and the threshold**, then report test-set accuracy, precision and recall **once**.
- Output: `model/reports/accuracy_report_financial.md` and `accuracy_report_medical.md`, with the split sizes, the selection method and the frozen threshold per domain.
- The threshold is part of the circuit, so changing it later means recompiling, regenerating keys, and rerunning tests and benchmarks for that domain.
- **Done when:** a model and threshold are selected on validation data for each domain, test results are documented once, and the domain config reflects both.

## Phase 2 — ONNX Export & EZKL Circuit Compilation
- Export each selected model to ONNX (`model/export_onnx.py --domain ...`). The threshold comparison is part of the exported computation.
- **The shipped circuit exposes only the claim** (the threshold result). The risk score is never a public output.
- **Pin the model in the circuit.** Set visibility so that inputs are private, the output is public (claim bit only), and parameters are fixed or otherwise committed, so the weights are baked into `vk.key`. Without this, a prover could run different weights and still produce a valid proof. Confirm the exact visibility option names in EZKL's docs.
- Compile each shipped circuit with EZKL (`circuit/compile.py --domain ...`) and generate `settings.json`, `pk.key`, `vk.key` and the SRS (KZG parameters) into `circuit/<domain>/`. Confirm the exact SRS step in EZKL's docs and cache the file so later runs work offline.
- **Also compile a test-only variant** per domain that outputs the score as well, with the same weights, quantization and settings. Keep it under `tests/circuits/<domain>/`, never in `circuit/<domain>/`.
- **Verify against the full test set of each domain:**
  - Scores: run every test record through the original model and the test-only variant, and compare within quantization tolerance.
  - Decisions: run every test record through the shipped circuit and compare its claim with the original model's threshold decision.
  - Document the match rate and every mismatch.
- **Done when:** both shipped circuits and both test-only variants compile, and the full-test-set comparison is documented for each domain.

## Phase 3 — Local Inference, Proof Client and Local Service
- Build `client/infer_and_prove.py --domain ...`: takes a raw record, runs local inference, generates a ZK proof + public threshold claim.
- Build `client/local_service.py`: a small Flask app bound to `127.0.0.1` only, with two routes:
  - `POST /predict-and-prove` takes `{ domain, record }` and returns `{ domain, proof, public_output }`.
  - `GET /domains` returns the frontend-safe part of the domain config (display name, feature schema, claim texts, disclaimer; no file paths). It carries no raw data.
- CORS allows only the frontend's local origin. The service never logs or stores the record.
- Test against multiple sample records per domain from `client/sample_records/`.
- Record informal proof-generation timing as a sanity check.
- **Done when:** the client and local service reliably produce a valid proof + claim for valid input in either domain, entirely on the local machine.

## Phase 4 — Flask Verifier API
- Build `server/app.py` with a single `/verify` route. It has no route that accepts a raw record.
- `/verify` accepts only `{ domain, proof, public_output }` and rejects any other fields with 400.
- Wrap EZKL's verification call in `server/verifier.py`. For each domain it loads `vk.key`, `settings.json` and the SRS. The verifier never needs `pk.key` or the ONNX model.
- **Derive the claim; never echo it.** After the proof verifies, read the claim bit from the public instances embedded in the proof (confirm the exact field in EZKL's proof format). If a client-supplied `public_output` does not match them, the result is invalid. Pick the claim text from the domain config: `claim_text_holds` or `claim_text_fails`.
- Response: `{ valid, claim_holds, claim }`. When the proof is invalid, `claim_holds` and `claim` are null.
- Write tests confirming:
  - valid proofs pass, and tampered or invalid proofs fail;
  - a proof checked against the other domain's files fails;
  - a payload with extra fields is rejected;
  - a valid proof whose claim is "not below threshold" returns `claim_holds: false` with the "fails" text, never the "holds" text;
  - a tampered `public_output` makes the result invalid;
  - a proof from a circuit compiled with different weights fails under the real `vk.key` (compile that altered-weights circuit under `tests/circuits/<domain>/`, never in `circuit/<domain>/`).
- **Done when:** the API correctly verifies real proofs for both domains, rejects invalid ones, and always returns a claim derived from the verified output.

## Phase 5 — React Frontend
- Fetch the form schema, claim texts and disclaimers at runtime from the local service (`GET /domains`). Do not import `config/domains.json` into the frontend; it sits outside the Vite root.
- Build the domain selector and the input form from that schema.
- The form sends the raw record only to the local service on `127.0.0.1`. The frontend then relays `{ domain, proof, public_output }` to the verifier.
- Build the proof-generation status pipeline and the result display, connected to the `/verify` response. Show three distinct result states: invalid proof; verified and the claim holds; verified and the claim does not hold. Show the domain's "demonstration only" disclaimer. Handle "local prover not reachable" as an explicit error state.
- **Done when:** a user can complete the full flow in the browser for either domain (frontend and local service on the same machine): pick domain → enter details → see proof generate → see verified result.

## Phase 6 — Benchmarking
- Build `benchmarks/run_benchmarks.py`: measures proof generation time, verification time and proof size across model sizes, EZKL quantization/precision settings and both domains.
- Write variant ONNX files, settings, keys and SRS to `benchmarks/circuits/<domain>/<variant>/`, never into `circuit/<domain>/`.
- Store results in `benchmarks/results/` (CSV/JSON + charts).
- **Done when:** there is real, reproducible benchmark data. This is the project's core research contribution; don't skip or rush it.

## Phase 7 — Testing, Edge Cases & Documentation
- Test threshold-comparison logic at boundary values (score exactly at / just above / just below threshold) under quantization, for each domain. Use the test-only variant to see scores and the shipped circuit to see claims.
- Test cross-domain safety: a proof for one domain must not verify under the other's files.
- Test the privacy boundary: the local service refuses non-local connections, and the verifier rejects unexpected fields.
- Fix any correctness bugs found.
- Write/update the README and finalize technical documentation.
- **Done when:** edge cases are verified correct and the codebase is documented well enough for someone else (or an examiner) to follow.

## Phase 8 — Report, Paper & Demo Prep
- Consolidate accuracy, proof-correctness and benchmark results for both domains into the project report.
- State the limitations plainly: a proof does not show the input is genuine; the Pima data covers only women of Pima heritage aged 21 or older, so the medical model will not generalize; German Credit is small and includes sensitive attributes.
- If pursuing a research paper, draft it from these results (every number from real runs).
- Prepare a demo script (pick domain → input → local proof → API verify → result) for the viva, covering both domains.
- Final round of testing as a buffer before submission.

---

## Out of Scope
Full versioned model registry and on-chain verifier. Do not build them.

---

**Current status:** Starting from scratch. No phase is complete. Today's starting point is **Phase 1**. Do not start Phase 2 until Phase 1's models, thresholds and accuracy reports are done and reviewed for both domains.
