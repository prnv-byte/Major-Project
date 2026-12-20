"""Phase 2, step 3: compare the circuits with the original PyTorch model on the FULL test split.

Run from the project root, after circuit/compile.py:
    python circuit/compare_test_set.py --domain financial
    python circuit/compare_test_set.py --domain medical

  scores    : test-only circuit (tests/circuits/<domain>/) vs PyTorch logit, within a tolerance declared up front
  decisions : shipped claim-only circuit (circuit/<domain>/) vs PyTorch claim (logit < threshold logit)
  proofs    : a small sample of real proofs on the shipped circuit, verified, with the claim read from the proof
Writes model/reports/circuit_report_<domain>.md listing every mismatch. Nothing is tuned here: the scales were
fixed by compile.py on train + validation records.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compile as zkc  # noqa: E402  (circuit/compile.py)

SCORE_TOLERANCE = 0.01  # logit units; declared before looking at test results


def circuit_outputs(compiled, settings_path, X: np.ndarray, work: Path) -> tuple:
    """Run the quantised circuit on every record. Returns (outputs array [n, n_outputs], failed indices)."""
    out_scales = zkc.read_settings(settings_path)["model_output_scales"]
    rows, failed = [], []
    for i, r in enumerate(X):
        try:
            rows.append(zkc.run_witness(compiled, out_scales, r, work))
        except Exception:
            failed.append(i)
            rows.append([float("nan")] * len(out_scales))
    return np.array(rows), failed


def compare(ref_logit, ref_claim, score_out, claim_out, failed_score, failed_claim, tol: float, threshold_logit: float) -> dict:
    """Pure comparison logic (unit-tested). score_out columns: [score, claim]; claim_out column: [claim]."""
    n = len(ref_logit)
    q_score, q_claim_s, q_claim = score_out[:, 0], score_out[:, 1], claim_out[:, 0]
    err = np.abs(q_score - ref_logit)
    ok_s = ~np.isnan(err)
    mism = [i for i in range(n) if i in failed_claim or q_claim[i] != ref_claim[i]]
    return {
        "n": n,
        "score_max_err": float(np.nanmax(err)), "score_mean_err": float(np.nanmean(err)),
        "score_outside_tol": [int(i) for i in np.where(ok_s & (err > tol))[0]] + [int(i) for i in failed_score],
        "claim_mismatches": mism,
        "claim_match_rate": 1 - len(mism) / n,
        "variant_vs_shipped_disagree": [i for i in range(n) if q_claim_s[i] != q_claim[i]],
        "margin": np.abs(ref_logit - threshold_logit),
        "q_score": q_score, "q_claim": q_claim, "err": err,
    }


def write_report(path: Path, domain_cfg: dict, meta: dict, res: dict, ref_logit, tol, proofs: dict) -> None:
    n, margin = res["n"], res["margin"]
    close = [i for i in np.argsort(margin)[:5]]
    near = int((margin <= res["score_max_err"]).sum())
    mm = res["claim_mismatches"]
    mm_rows = "\n".join(f"| {i} | {ref_logit[i]:.4f} | {res['q_score'][i]:.4f} | {margin[i]:.4f} | {int(res['q_claim'][i])} |"
                        for i in mm) or "| none | | | | |"
    close_rows = "\n".join(f"| {i} | {ref_logit[i]:.4f} | {res['q_score'][i]:.4f} | {margin[i]:.4f} |" for i in close)
    path.write_text(f"""# Circuit correctness report: {domain_cfg['display_name']}

> {domain_cfg['disclaimer']}

## Circuit settings
- ezkl {meta['ezkl_version']}; input scale {meta['input_scale']}, parameter scale {meta['param_scale']}, logrows {meta['logrows']}
- Visibility: input private, parameters fixed (weights pinned in vk.key), output public (claim bit only)
- SRS: {meta['srs_source']}
- Scales were chosen on train + validation records only; this comparison uses the full test split ({n} records)

## Scores (test-only circuit vs PyTorch, logit units)
- Tolerance (declared in advance): {tol}
- Max absolute error: {res['score_max_err']:.2e}; mean absolute error: {res['score_mean_err']:.2e}
- Records outside tolerance (including witness failures): {len(res['score_outside_tol'])}

## Decisions (shipped claim-only circuit vs PyTorch)
- Claim agreement: {n - len(mm)} of {n} ({res['claim_match_rate']:.2%})
- Test-only variant and shipped circuit disagree on {len(res['variant_vs_shipped_disagree'])} records

| Test record | PyTorch logit | Circuit logit | Distance to threshold | Circuit claim |
|---|---|---|---|---|
{mm_rows}

## Records closest to the threshold
Threshold logit: {meta['threshold_logit']:.4f}. Records within the circuit's maximum score error of the threshold: {near} of {n}.

| Test record | PyTorch logit | Circuit logit | Distance to threshold |
|---|---|---|---|
{close_rows}

## Proof sample (shipped circuit)
- Real proofs generated and verified: {proofs['n']}; the claim read from each proof's public instance matched the PyTorch claim
- Informal timing on this machine: mean prove {proofs['mean_prove']:.2f} s, mean verify {proofs['mean_verify']:.3f} s, proof size about {proofs['proof_bytes']} bytes

## Notes
- Imputation and one-hot encoding happen outside the circuit; standardisation is inside it. The proof does not show the input is genuine.
- Quantisation can flip the decision for records very close to the threshold; any such record is listed above.
""", encoding="utf-8")


def run(domain: str, tol: float, n_prove: int) -> None:
    import torch
    from circuit_io import raw_circuit_inputs
    from data_prep import Preprocessor, load_domain, make_splits
    from export_onnx import load_frozen
    from train import build_model

    cfg = json.loads((ROOT / "config" / "domains.json").read_text())[domain]
    cdir, tdir = ROOT / "circuit" / domain, ROOT / "tests" / "circuits" / domain
    meta = json.loads((cdir / "circuit_meta.json").read_text())
    _, prep, frozen, saved = load_frozen(domain)
    Xdf, y = load_domain(domain)
    Xdf = Xdf[prep.numeric + prep.categorical]
    test = make_splits(y)["test"]
    x_raw = raw_circuit_inputs(prep, Xdf.iloc[test])
    model = build_model(saved["input_dim"], saved["hidden"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    with torch.no_grad():
        ref_logit = model(torch.from_numpy(prep.transform(Xdf.iloc[test]))).squeeze(1).numpy().astype(np.float64)
    t = frozen["threshold_logit"]
    ref_claim = (ref_logit < t).astype(float)

    work = tdir / "_cmp_work"
    work.mkdir(parents=True, exist_ok=True)
    print(f"[{domain}] running the test-only circuit on {len(test)} test records...")
    score_out, f_s = circuit_outputs(tdir / "score_model.compiled", tdir / "score_settings.json", x_raw, work)
    print(f"[{domain}] running the shipped circuit...")
    claim_out, f_c = circuit_outputs(cdir / "model.compiled", cdir / "settings.json", x_raw, work)
    res = compare(ref_logit, ref_claim, score_out, claim_out, set(f_s), set(f_c), tol, t)

    rng = np.random.default_rng(42)
    pick = list(np.argsort(res["margin"])[: n_prove // 2]) + list(rng.choice(len(test), n_prove - n_prove // 2, replace=False))
    stats = [zkc.smoke_prove(cdir, x_raw[i], int(ref_claim[i]), work) for i in dict.fromkeys(int(p) for p in pick)]
    proofs = {"n": len(stats), "mean_prove": float(np.mean([s["prove_seconds"] for s in stats])),
              "mean_verify": float(np.mean([s["verify_seconds"] for s in stats])),
              "proof_bytes": int(np.mean([s["proof_bytes"] for s in stats]))}
    import shutil
    shutil.rmtree(work, ignore_errors=True)

    report = ROOT / "model" / "reports" / f"circuit_report_{domain}.md"
    write_report(report, cfg, meta, res, ref_logit, tol, proofs)
    print(f"[{domain}] score max error {res['score_max_err']:.2e}; outside tolerance {len(res['score_outside_tol'])}")
    print(f"[{domain}] claim agreement {len(test) - len(res['claim_mismatches'])}/{len(test)}; mismatches at test records {res['claim_mismatches']}")
    print(f"[{domain}] proofs verified: {proofs['n']}. Report: {report}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["financial", "medical"], required=True)
    ap.add_argument("--tolerance", type=float, default=SCORE_TOLERANCE)
    ap.add_argument("--prove-sample", type=int, default=10)
    a = ap.parse_args()
    run(a.domain, a.tolerance, a.prove_sample)
