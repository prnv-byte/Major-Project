# Architecture.md

## High-Level Flow

```
┌────────────────────────────────────────────┐
│   User Device (local only)                 │
│                                            │
│  React frontend ──► Local service          │
│                     (127.0.0.1 only)       │
│  Raw record + domain                       │
│    → model + EZKL (infer + prove)          │
│                                            │
│  Raw data NEVER leaves this device         │
└───────────────────┬────────────────────────┘
                    │ domain + proof + public output (claim bit)
                    ▼
┌────────────────────────────────────────────┐
│   Verifier API (Flask, separate service)   │
│                                            │
│  /verify only → loads that domain's        │
│  vk.key + settings.json + SRS, checks proof│
│  and derives the claim from the proof      │
└───────────────────┬────────────────────────┘
                    │ valid + claim_holds + claim text
                    ▼
          Frontend displays the result
```

Reusable abstraction: **Record → Model → Threshold Claim → ZK Proof → Verifier**. One shared pipeline serves both the financial and the medical domain. Only the domain-specific parts change per domain.

## Two Services, Two Boundaries

| | Local service | Verifier API |
|---|---|---|
| Location | `client/local_service.py` | `server/app.py` |
| Runs on | The user's own machine | A separate process; can be a different machine |
| Bound to | `127.0.0.1` only; refuses other addresses | Any address the demo needs |
| Accepts | `{ domain, record }` (raw record) | `{ domain, proof, public_output }` only |
| Routes | `POST /predict-and-prove`, `GET /domains` | `POST /verify` |
| Files it needs | model, `pk.key`, `settings.json`, SRS, domain config | `vk.key`, `settings.json`, SRS, domain config (never `pk.key` or the model) |
| CORS | Only the frontend's local origin | As needed for the frontend |
| Must never | Log or store the record; accept non-local connections | Accept a raw record or any extra field |

The demo runs the frontend and the local service on the same machine, so the browser can reach `127.0.0.1`.

## Circuit Output: Claim Only

- The **shipped circuit** (`circuit/<domain>/`) exposes only the claim, which is the threshold result. The risk score is never a public output, because publishing it would reveal more than the claim.
- Correctness testing needs the score, so each domain also gets a **test-only variant** with the same weights, quantization and settings that additionally outputs the score. It lives in `tests/circuits/<domain>/`, never in `circuit/<domain>/`.
- Scores are compared on the test-only variant (within quantization tolerance). Threshold decisions are compared on the shipped circuit.

## Circuit Visibility and Model Commitment

The claim "the agreed model ran correctly" holds only if the weights are pinned by the verification key. If the model parameters were private (as far as I know, EZKL's default), a prover could run different weights and still produce a proof that verifies. So the shipped circuit uses these visibility settings:

- **Inputs:** private.
- **Output:** public, claim bit only.
- **Parameters:** fixed (or otherwise committed), so the weights are baked into the circuit and therefore into `vk.key`.

Confirm the exact visibility option names in EZKL's docs, as with the claim-bit field.

Trade-off: with fixed parameters the model weights are effectively public. That is acceptable here, because the model is trained on a public dataset and the claim being proved is about the user's input, not about hiding the model. Keeping weights private but committed (for example by a hash) is an alternative; check EZKL's docs before choosing it.

A Phase 4 test confirms the pinning: a proof from a circuit compiled with different weights must fail under the real `vk.key`.

## Domain Config (core)

A simple domain config replaces a full model registry. It maps each domain to everything that differs between domains. Store it in one place (`config/domains.json`) and have every Python component read from it.

| Field | Financial | Medical |
|---|---|---|
| `name` | `financial` | `medical` |
| `display_name` | Credit risk | Diabetes risk |
| dataset | German Credit (Statlog) | Pima Indians Diabetes |
| feature schema | names, types, ranges of input features | same, for medical features |
| model | selected in Phase 1 | selected in Phase 1 |
| threshold | frozen at end of Phase 1 | frozen at end of Phase 1 |
| `claim_text_holds` | "Credit risk is below the threshold" | "Diabetes risk is below the threshold" |
| `claim_text_fails` | "Credit risk is not below the threshold" | "Diabetes risk is not below the threshold" |
| `disclaimer` | "Demonstration only. Not a credit decision." | "Demonstration only. Not a medical diagnosis." |
| circuit directory | `circuit/financial/` | `circuit/medical/` |
| circuit files | `model.onnx`, `settings.json`, `pk.key`, `vk.key`, SRS | same |

Rules:
- Feature names, thresholds, claim wording, disclaimers and paths come from this config, never hardcoded in `client/`, `server/` or generic UI components.
- **The threshold is part of the circuit.** The comparison runs inside the proof, so the claim itself is attested. Changing a threshold means recompiling the circuit, regenerating keys, and rerunning the tests and benchmarks for that domain.
- **The frontend does not import this file.** `config/domains.json` sits outside the Vite root. The frontend fetches the frontend-safe part (display name, feature schema, claim texts, disclaimer; no paths) at runtime from the local service's `GET /domains`.

## Domain-Specific vs Shared Parts

| Domain-specific (from config and per-domain folders) | Shared (one implementation for both domains) |
|---|---|
| Dataset and feature schema | EZKL compile / prove / verify workflow |
| Trained model and accuracy report | Local client logic and local service |
| Threshold, claim texts, disclaimer | Verifier API contract |
| Circuit files and keys | Pipeline status UI, proof console card, result card |
| Input form fields (rendered from the fetched schema) | Benchmark harness |
| Sample records | Test utilities |

## Tech Stack

| Layer | Choice | Notes |
|---|---|---|
| Model training | PyTorch | logistic regression / small feed-forward NN |
| Model export | ONNX | intermediate format required by EZKL |
| ZK circuit + proving | EZKL (Halo2, KZG commitments) | Rust-based, installed via pip/cargo |
| Local client + service | Python (Flask) | runs inference + proof generation on-device |
| Verifier | Flask | Python, minimal REST API |
| Frontend | React (Vite) | lightweight, no Next.js/SSR |
| Datasets | German Credit (Statlog); Pima Indians Diabetes | public, small tabular data (backup medical: Heart Disease, UCI Cleveland) |
| Dev tooling | Git, VS Code | version control, no cloud dependency required |

## Folder Structure

```
zkml-risk-prediction/
├── docs/
│   ├── PRD.md
│   ├── Architecture.md
│   ├── Rules.md
│   ├── Phases.md
│   ├── Design.md
│   └── Memory.md
│
├── config/
│   └── domains.json            # domain → dataset, features, model, threshold, claim texts, disclaimer, circuit dir
│
├── model/
│   ├── data/
│   │   ├── financial/          # raw + processed (gitignored if large)
│   │   └── medical/
│   ├── train.py                # --domain financial|medical; train/validation/test split
│   ├── export_onnx.py          # --domain
│   ├── checkpoints/
│   │   ├── financial/
│   │   └── medical/
│   └── reports/
│       ├── accuracy_report_financial.md
│       └── accuracy_report_medical.md
│
├── circuit/
│   ├── compile.py              # --domain
│   ├── financial/              # shipped, claim-only: model.onnx, settings.json, pk.key, vk.key, SRS
│   └── medical/                # same files
│
├── client/
│   ├── infer_and_prove.py      # --domain; local inference + proof generation
│   ├── local_service.py        # 127.0.0.1 only; /predict-and-prove, /domains
│   └── sample_records/
│       ├── financial/
│       └── medical/
│
├── server/
│   ├── app.py                  # verifier Flask app entrypoint
│   ├── routes/
│   │   └── verify.py           # the only route
│   ├── verifier.py             # wraps EZKL verify(); loads vk + settings + SRS per domain; derives the claim
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/         # DomainSelector, InputForm, ProofStatus, ResultCard
│   │   ├── pages/
│   │   ├── api/                # wrappers: local service client, verifier client
│   │   └── App.jsx
│   ├── package.json
│   └── vite.config.js
│
├── tests/
│   ├── circuits/               # test-only circuits: score-output variant + altered-weights circuit (gitignored keys): <domain>/
│   └── ...                     # pytest files
│
├── benchmarks/
│   ├── run_benchmarks.py       # proof/verify time + proof size vs model size, precision, domain
│   ├── circuits/               # benchmark variants (gitignored): <domain>/<variant>/ with onnx, settings, keys, SRS
│   └── results/                # CSV/JSON outputs + charts
│
└── README.md
```

## Data Flow (step-by-step)

1. The frontend fetches the form schema, claim texts and disclaimers from the local service (`GET /domains`). The user picks a domain and enters their details.
2. The frontend sends `{ domain, record }` to the **local service** at `127.0.0.1`. This is the only place the raw record goes.
3. The local service runs the domain's model, then invokes EZKL to generate a zero-knowledge proof whose public output is the claim bit. It returns `{ domain, proof, public_output }`.
4. The frontend sends only `{ domain, proof, public_output }` over HTTP to the verifier's `/verify` endpoint.
5. The verifier loads that domain's `vk.key`, `settings.json` and SRS and checks the proof through EZKL.
6. If the proof is valid, the verifier reads the claim bit from the proof's own public instances and picks the matching claim text from the domain config. It returns `{ valid, claim_holds, claim }`.
7. The frontend displays one of three states (invalid proof; verified and claim holds; verified and claim does not hold) with the domain's disclaimer.

## API Contract

### Local service (localhost only)
- `POST /predict-and-prove`
  - Input: `{ domain, record }` where `record` is the raw feature set
  - Output: `{ domain, proof, public_output }`
- `GET /domains`
  - Output: for each domain, the display name, feature schema, claim texts and disclaimer. No paths, no keys, no raw data.
- Bound to `127.0.0.1`. Rejects non-local connections. Never logs or stores the record.

### Verifier API: `POST /verify`
- Input: `{ domain, proof, public_output }`: no raw data
- Output: `{ valid: boolean, claim_holds: boolean | null, claim: string | null }`
- **The claim is derived, never echoed.** `claim_holds` comes from the public instances embedded in the verified proof (confirm the exact field in EZKL's proof format). `claim` is the config's `claim_text_holds` or `claim_text_fails`. A client-supplied `public_output` that does not match the proof's own instances makes the result invalid. When `valid` is false, `claim_holds` and `claim` are null.
- Unknown domain, malformed input or **any extra field** returns 400. A proof checked against the wrong domain's files must return `valid: false`.

## Out of Scope (do not build)
- Full versioned model registry (by circuit hash).
- On-chain verifier (Solidity contract generated via EZKL, gas benchmarking).

If revisited later, both would plug into the same `domain + proof + public_output` interface without changing the client or the core circuit workflow.
