"""Reload the frozen artifacts the way Phase 3 will (JSON preprocessor + model.pt) and check they
reproduce the test confusion matrix written in the accuracy report. This does not select or tune
anything; it only confirms the saved files match what was reported."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from data_prep import Preprocessor, load_domain, make_splits  # noqa: E402
from metrics import rates  # noqa: E402
from train import build_model, predict_proba  # noqa: E402


@pytest.mark.parametrize("domain", ["financial", "medical"])
def test_frozen_artifacts_reproduce_report(domain):
    ckpt = ROOT / "model" / "checkpoints" / domain
    report = ROOT / "model" / "reports" / f"accuracy_report_{domain}.md"
    if not (ckpt / "frozen.json").exists() or not report.exists():
        pytest.skip("domain not frozen yet")
    frozen = json.loads((ckpt / "frozen.json").read_text())
    prep = Preprocessor.from_dict(json.loads((ckpt / "preprocessor.json").read_text()))
    saved = torch.load(ckpt / "model.pt")
    model = build_model(saved["input_dim"], saved["hidden"])
    model.load_state_dict(saved["state_dict"])
    model.eval()

    X, y = load_domain(domain)
    X = X[prep.numeric + prep.categorical]
    test_idx = make_splits(y)["test"]
    xt = prep.transform(X.iloc[test_idx])
    p = predict_proba(model, xt)

    r = rates(y[test_idx], p, frozen["threshold"])
    m = re.search(r"TP (\d+), FP (\d+), TN (\d+), FN (\d+)", report.read_text())
    assert (r["tp"], r["fp"], r["tn"], r["fn"]) == tuple(int(g) for g in m.groups())

    # Phase 2 will compare the logit to the threshold's logit; both rules must give the same decision.
    with torch.no_grad():
        z = model(torch.from_numpy(xt)).squeeze(1).numpy()
    assert np.array_equal(z >= frozen["threshold_logit"], p >= frozen["threshold"])
