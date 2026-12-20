# Rules.md — Boundaries for AI-assisted coding

## Hard Rules (never break these)
1. **Raw data never leaves the user's device, and never reaches the verifier.**
   - Raw financial or medical records are handled only by the **local service** (see `Architecture.md`), which binds to `127.0.0.1` and refuses connections from any other address.
   - Raw records must never be sent to the verifier API, logged to a file, or written to any database.
   - The verifier API accepts only `{ domain, proof, public_output }`. Any request with extra fields is rejected with 400.
   - The local service's CORS policy allows only the frontend's own local origin.
2. **Never fake or mock a proof result to make a demo "work."** If EZKL proof generation or verification fails, surface the actual error. Do not hardcode `valid: true` anywhere, even temporarily. This defeats the entire point of the project.
3. **Never commit secrets, API keys, or `.env` files.** Use `.env.example` for documenting required variables.
4. **Do not fabricate benchmark numbers.** All numbers in `benchmarks/results/` must come from an actual run of `run_benchmarks.py`. If asked to "fill in" benchmark data before it exists, refuse and generate it instead.
5. **Use only public, de-identified datasets.** Never use real customer or patient records, not even in tests, demos or fixtures.
6. **The verifier never echoes a client-supplied claim.** The claim it returns is derived from the verified proof's own public output and the domain config's claim texts. A client-supplied `public_output` that does not match the proof makes the result invalid.

## Project Scope
- This is the **major project**, built from scratch. Both domains, **financial** (German Credit) and **medical** (Pima Indians Diabetes), are core and built together on one shared pipeline.
- A simple **domain config** maps each domain to its dataset, features, model, threshold, claim texts (holds / fails), disclaimer, circuit files and keys.
- A full versioned model registry and an on-chain verifier are **out of scope**. Do not build them.

## Two Services, Two Boundaries
- **Local service** (`client/local_service.py`): handles raw records, runs inference and proving. Bound to `127.0.0.1` only. Never exposed to a network.
- **Verifier API** (`server/`): handles only `{ domain, proof, public_output }`. It has no route that accepts a raw record.
- Never merge these into one app or add a raw-record route to the verifier.

## Libraries — Use
- **Python:** PyTorch, `ezkl`, `onnx`, `onnxruntime`, Flask, `pytest` for tests
- **Frontend:** React (Vite), plain `fetch`/`axios`, minimal state management (React state/hooks, no Redux)
- **Data:** `pandas`, `scikit-learn` (for preprocessing / baseline comparison only, not for the final provable model)

## Libraries — Avoid
- No Next.js / SSR frameworks for the frontend.
- No large NN architectures (transformers, deep CNNs). Circuit size and proving time will blow up. Stick to logistic regression or a small feed-forward NN (1-2 hidden layers, small width).
- No GPU-dependent proving setup. The project should run on a standard laptop.
- No ORMs / databases unless a real need arises. This project does not persist raw data, and shouldn't.

## Error Handling Conventions
- **Python (local service / verifier):** use explicit `try/except` blocks around EZKL calls and model inference. Return meaningful error messages and correct HTTP status codes (400 for bad input, unknown domain or unexpected fields, 500 for server-side failure). Never a silent `pass`.
- **React:** every API call must handle the error case in the UI (show a clear error state, not a blank screen or infinite spinner). This includes "local prover not reachable on this device".
- Circuit/proof failures are first-class errors, not edge cases. Log them clearly during development, without logging raw input data.

## Code Style
- Python: PEP8, type hints where reasonable, docstrings on non-trivial functions.
- JS/React: functional components + hooks, `camelCase` for variables/functions, `PascalCase` for components.
- Keep functions small and single-purpose. This codebase will be read by an examiner/panel, so clarity matters as much as correctness.
- **Domain details come from the domain config.** Feature names, thresholds, claim wording, disclaimers and circuit/key paths must not be hardcoded in `client/`, `server/` or generic UI components.
- **Never mix domain artifacts.** Each domain has its own model, circuit and keys. A proof must always be verified with its own domain's verification key, settings and SRS.
- **Keep benchmark and test artifacts separate.** Benchmark variants go under `benchmarks/circuits/`. Test-only circuits (the score-output variant and the altered-weights circuit for the pinning test) go under `tests/circuits/<domain>/`. Neither ever goes into `circuit/<domain>/`, so the real keys are never touched.
- **The shipped circuit exposes only the claim.** The risk score is never a public output.
- **Pin the model in the circuit.** Inputs private, output public (claim bit only), parameters fixed or committed, so the weights are baked into `vk.key` and a prover cannot swap models.
- **The frontend does not import `config/domains.json`.** It fetches the frontend-safe part at runtime from the local service's `GET /domains`.
- **Thresholds are part of the circuit.** Do not change a domain's threshold casually after Phase 1. A change means recompiling the circuit, regenerating keys, and rerunning tests and benchmarks for that domain.

## What the AI Should Do
- Ask before making an architectural decision not already covered in `Architecture.md`.
- Write tests for circuit correctness before considering a phase "done": for **each domain**, run the **full test set** through both the original model and the circuit and compare.
- Update `Memory.md` at the end of every work session with what was completed, what's next, and any gotchas discovered.
- Flag anything that looks like it will blow up proof generation time (e.g. accidentally increasing model size) before implementing it.
- Keep evaluation honest: fit preprocessing on the training split only, choose models and thresholds on validation data only (or on cross-validation folds drawn only from the training and validation splits, with preprocessing refit inside each fold), and report test-set results once, after freezing both. When cross-validation is used, the final preprocessing and model are then fit on train + validation together; the test split is still never touched until both are frozen.

## What the AI Should NOT Do
- Should not skip straight to frontend polish before the core proof pipeline (`model` → `circuit` → `client` → `server`) works end-to-end for both domains.
- Should not silently change the chosen datasets, model architecture or tech stack without flagging it first.
- Should not build the model registry or on-chain verifier, or add domains beyond financial and medical.
- Should not reduce or bypass the "raw data never leaves the device" rule for convenience, even in dev/test code. Build test fixtures that respect the same boundary.
- Should not present the system as a medical diagnostic tool or a real credit-decision system. It is an academic proof of concept. Every result view shows a "demonstration only" note, for both domains.
