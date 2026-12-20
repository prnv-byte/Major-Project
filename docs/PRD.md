# PRD.md — Project Requirements Document

## Project Name
Privacy-Preserving Medical/Financial Risk Prediction using Zero-Knowledge Machine Learning (ZKML)

## Problem Statement
Risk-assessment systems today ask people to hand over complete raw records to a third party.

- **Financial:** lenders require bank statements, transaction history and credit history. This creates privacy exposure and regulatory risk (e.g. India's DPDP Act 2023).
- **Medical:** insurers, clinics and employers receive full health records even when they only need a risk answer. Health data is among the most sensitive personal data.

We need a way for a person to *prove* a claim about their risk ("my risk score is below threshold X") without revealing the underlying raw data to anyone.

## Goal
Build one working end-to-end pipeline, serving **both the financial and the medical domain**, where:
1. A user's raw record never leaves their device.
2. A machine learning model runs locally and produces a risk-threshold claim.
3. A zero-knowledge proof is generated locally, proving the claim was computed correctly by the agreed model.
4. A verifier service checks the proof's validity without ever seeing the raw data.

## Project Scope
This is the **major project**, built from scratch. There is no separate minor project in this plan.

- **Both domains are core** and are built together on a shared pipeline: Record → Model → Threshold Claim → ZK Proof → Verifier.
- **Domain config (in scope):** a simple configuration maps each domain to its dataset, feature schema, model, threshold, claim wording, disclaimer, circuit and keys. One client, one verifier API and one frontend serve both domains.
- **Two separate services:** a local-only service handles raw records and proving; the verifier API accepts only proofs.
- **Model registry and on-chain verifier (out of scope):** a full versioned registry (by circuit hash) and a Solidity verifier are not part of this project.

## Domains

| | Financial | Medical |
|---|---|---|
| Claim | "My credit risk is below threshold X" | "My diabetes risk is below threshold X" |
| Applicant (data owner) | Loan applicant | Patient or policy applicant |
| Verifier | Lender or bank | Insurer, clinic or employer |
| Dataset | German Credit (Statlog) | Pima Indians Diabetes (backup: Heart Disease, UCI Cleveland) |
| Model | Logistic regression, compared with a small NN | Same |
| Domain-specific concern | Fairness (age, gender attributes), DPDP Act | Sensitivity of health data, cost of false negatives (threshold chosen with recall in mind) |

## Target Users / Personas
- **Applicant / patient (data owner):** wants privacy; does not want to hand over raw records.
- **Verifier (lender, bank, insurer, clinic):** wants a trustworthy answer to "is this person below the risk threshold?" without taking on liability for storing sensitive data.
- **Project evaluators (Amity panel / examiners):** the immediate audience for the demo; they care about correctness, a working proof pipeline and clear benchmarks.

This is an academic proof of concept, not a production product. It is **not** a medical diagnostic tool or a real credit-decision system, and every result view says so. The personas above are simulated in the demo.

## Core Features
1. **Model training (per domain):** logistic regression / small feed-forward NN trained on a public dataset with a train/validation/test split (model and threshold chosen on validation, test results reported once), with a documented accuracy report for each domain.
2. **Domain config:** one place that defines each domain's dataset, features, model, threshold, claim text, disclaimer, circuit directory and keys.
3. **ONNX export + EZKL circuit compilation (per domain):** convert each trained model, including the threshold comparison, into a zero-knowledge circuit (Halo2 via EZKL), with its own settings, proving and verification keys, and SRS. The shipped circuit exposes only the claim, never the risk score, and the model weights are pinned in the verification key so a prover cannot swap models.
4. **Local inference + proof-generation client and local service:** takes a raw record and a domain, runs inference locally, produces a ZK proof and a public threshold claim. The local service is bound to `127.0.0.1` only. No raw data leaves this boundary.
5. **Flask verifier API:** a single `/verify` route that accepts only the domain, proof and public output, never raw data. The claim it returns is derived from the verified proof, not echoed from the client.
6. **React frontend:** domain selector, input form, local inference status, proof generation progress, verification result with a "demonstration only" note. Never sends raw data to the verifier.
7. **Benchmarking:** proof generation time, verification time and proof size vs. model size, quantization precision and domain (this is the project's core research contribution).

## Out of Scope
- Full versioned model registry (by circuit hash).
- On-chain verifier (Solidity contract, gas-metered verification).
- Domains beyond financial and medical.
- Real patient or real customer data; only public, de-identified datasets are used.
- Any production, clinical or lending use.

## Success Criteria
- Proof correctness: for each domain, the circuit output matches the original model on the **full test set** (threshold decisions compared on the shipped circuit; scores compared within quantization tolerance on a test-only variant that also outputs the score). Every mismatch is documented.
- End-to-end demo works live for both domains: input → local proof → API verification → result, with zero raw data sent to the verifier.
- A proof made for one domain does not verify under the other domain's files, and a proof from a circuit with different weights does not verify under the real verification key.
- Benchmark data collected and documented (proof time vs. model size, precision and domain).
- Codebase, report and (if pursued) research paper ready for submission and viva.

## Known Limitations (state these in the report)
- **Input authenticity:** a proof shows the agreed model ran correctly on the given input. It does not show the input is genuine.
- **Medical data coverage:** the Pima dataset covers only women of Pima heritage aged 21 or older, so the medical model will not generalize to other populations.
- **Financial data:** German Credit is small (1,000 rows) and includes sensitive attributes such as age and gender.
- **Quantization:** fixed-point rounding can flip the decision for records close to the threshold.
- **Model scale:** only small models are practical; proving time grows quickly with model size.

## Key Constraint (non-negotiable)
Raw user data must never be transmitted off the local device or to the verifier. Only the zero-knowledge proof, the domain identifier and the public threshold claim are ever sent to the verifier. This is a hard rule throughout implementation (see `Rules.md`), for financial and medical records alike.
