"""Create demo records from rows of the PUBLIC datasets (de-identified; train + validation rows only, never test).

    python client/make_sample_records.py --domain financial
    python client/make_sample_records.py --domain medical

Per domain: low_risk (claim should hold), high_risk (claim should fail), borderline (closest to the threshold),
and, if some rows have missing values (Pima), borderline_with_missing_values. Excluded features are left out,
matching the form schema. Needs circuit/compile.py to have run (uses the test-only score model to rank rows).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from circuit_io import raw_circuit_inputs  # noqa: E402
from data_prep import Preprocessor, load_domain, make_splits  # noqa: E402


def to_json_value(v):
    if pd.isna(v):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        v = float(v)
        return int(v) if v.is_integer() else round(v, 6)
    return str(v)


def run(domain: str) -> None:
    cfg = json.loads((ROOT / "config" / "domains.json").read_text())[domain]
    ckpt = ROOT / "model" / "checkpoints" / domain
    prep = Preprocessor.from_dict(json.loads((ckpt / "preprocessor.json").read_text()))
    t = json.loads((ckpt / "frozen.json").read_text())["threshold_logit"]
    X, y = load_domain(domain)
    X = X[prep.numeric + prep.categorical]
    sp = make_splits(y)
    idx = np.sort(np.concatenate([sp["train"], sp["val"]]))
    Xi = X.iloc[idx]
    sess = ort.InferenceSession(str(ROOT / "tests" / "circuits" / domain / "model_score.onnx"))
    raw = raw_circuit_inputs(prep, Xi)
    score = np.array([float(sess.run(["score"], {"input": r[None, :]})[0][0, 0]) for r in raw])
    complete = ~Xi[prep.numeric].isna().any(axis=1).to_numpy()

    def pick(mask, key, largest=False):
        cand = np.where(mask)[0]
        k = key[cand]
        return int(cand[np.argmax(k) if largest else np.argmin(k)])

    picks = {"low_risk": pick(complete, score), "high_risk": pick(complete, score, largest=True),
             "borderline": pick(complete, np.abs(score - t))}
    if (~complete).any():
        picks["borderline_with_missing_values"] = pick(~complete, np.abs(score - t))
    out_dir = ROOT / "client" / "sample_records" / domain
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [f["name"] for f in cfg["features"]]
    for name, i in picks.items():
        row = Xi.iloc[i]
        (out_dir / f"{name}.json").write_text(json.dumps({n: to_json_value(row[n]) for n in names}, indent=2))
        print(f"[{domain}] {name}: float claim {'holds' if score[i] < t else 'fails'} (logit {score[i]:.3f}, threshold {t:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["financial", "medical"], required=True)
    run(ap.parse_args().domain)
