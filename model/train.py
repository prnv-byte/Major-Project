"""Phase 1: select model + threshold on validation data, freeze, report test once.

Run from the project root:
    python model/train.py --domain financial
    python model/train.py --domain medical

Flow: split 70/15/15 -> choose model (and threshold) on validation, or on
stratified k-fold CV over train+val when validation is too small -> write the
frozen artifacts -> evaluate on the test split exactly once -> write the report.
A frozen.json blocks accidental reruns (a new threshold means a new circuit).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

from data_prep import ROOT, SEED, SPECS, Preprocessor, load_domain, make_splits
from metrics import choose_threshold, compute_metrics

CONFIG_PATH = ROOT / "config" / "domains.json"
CANDIDATES = {"logreg": [], "nn_8": [8], "nn_8_4": [8, 4]}  # hidden layer widths
EPOCHS, LR, WEIGHT_DECAY, CV_FOLDS = 300, 0.01, 1e-3, 5
MIN_VAL_POSITIVES = 50  # below this, validation is too small for a stable threshold -> use CV


def build_model(input_dim: int, hidden: list) -> nn.Sequential:
    layers, prev = [], input_dim
    for width in hidden:
        layers += [nn.Linear(prev, width), nn.ReLU()]
        prev = width
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def fit_model(X: np.ndarray, y: np.ndarray, hidden: list) -> nn.Sequential:
    """Full-batch Adam, fixed epochs (no early stopping, so no data is used to stop)."""
    torch.manual_seed(SEED)
    model = build_model(X.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(X)
    yt = torch.from_numpy(y.astype(np.float32)).unsqueeze(1)
    model.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss_fn(model(xt), yt).backward()
        opt.step()
    model.eval()
    return model


def predict_proba(model: nn.Sequential, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).squeeze(1).numpy()


def fit_predict(Xfit, yfit, Xev, hidden, numeric, categorical):
    """Fit preprocessing AND model on the fit rows only, predict the eval rows."""
    prep = Preprocessor(numeric, categorical).fit(Xfit)
    model = fit_model(prep.transform(Xfit), yfit, hidden)
    return predict_proba(model, prep.transform(Xev))


def select_on_validation(X, y, sp, numeric, categorical):
    scores, probs = {}, {}
    for name, hidden in CANDIDATES.items():
        p = fit_predict(X.iloc[sp["train"]], y[sp["train"]], X.iloc[sp["val"]], hidden, numeric, categorical)
        scores[name], probs[name] = float(roc_auc_score(y[sp["val"]], p)), p
    best = max(scores, key=scores.get)
    return scores, best, y[sp["val"]], probs[best]


def select_on_cv(X, y, sp, numeric, categorical):
    """Stratified k-fold over train+val; preprocessing is refit inside every fold."""
    pool = np.sort(np.concatenate([sp["train"], sp["val"]]))
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    scores, oofs = {}, {}
    for name, hidden in CANDIDATES.items():
        oof = np.zeros(len(pool))
        for tr, ev in skf.split(pool, y[pool]):
            oof[ev] = fit_predict(X.iloc[pool[tr]], y[pool[tr]], X.iloc[pool[ev]], hidden, numeric, categorical)
        scores[name], oofs[name] = float(roc_auc_score(y[pool], oof)), oof
    best = max(scores, key=scores.get)
    return scores, best, y[pool], oofs[best]


def feature_schema(X: pd.DataFrame, numeric: list, categorical: list) -> list:
    """Frontend-safe feature schema (no paths). Category labels are placeholders until Phase 5."""
    schema = [{"name": c, "type": "number", "min": float(X[c].min()), "max": float(X[c].max())} for c in numeric]
    for c in categorical:
        vals = sorted(X[c].dropna().unique().tolist())
        schema.append({"name": c, "type": "category", "options": [{"value": v, "label": v} for v in vals]})
    return schema


def write_report(path: Path, cfg: dict, info: dict) -> None:
    t = info["test"]
    sel = info["selection_metrics"]
    rows = "\n".join(f"| {n} | {s:.4f} |" for n, s in info["scores"].items())
    missing = ""
    if info["missing"]:
        missing = "\n## Missing values (zeros treated as missing, median-imputed from the fitting rows)\n\n" + \
                  "\n".join(f"- {k}: {v} of {info['n']}" for k, v in info["missing"].items()) + "\n"
    path.write_text(f"""# Accuracy report: {cfg['display_name']} ({cfg['dataset']['name']})

> {cfg['disclaimer']}

## Data and splits
- Rows: {info['n']}; high-risk (class 1): {info['positives']} ({info['positives'] / info['n']:.1%}). Target: {cfg['dataset']['target']}
- Split 70/15/15, stratified, seed {SEED}: train {info['sizes']['train']}, validation {info['sizes']['val']}, test {info['sizes']['test']}
- Excluded features: {info['excluded'] or 'none'}
- Preprocessing: median imputation, standardisation, one-hot; fit on {info['fit_desc']}
{missing}
## Selection
- Method: **{info['mode']}** ({info['mode_reason']})
- Candidate scores (ROC AUC on {info['sel_data']}):

| Candidate | AUC |
|---|---|
{rows}

- Selected: **{info['best']}** (hidden layers: {CANDIDATES[info['best']] or 'none, logistic regression'}), final model fit on {info['fit_desc']}
- Threshold policy: `{json.dumps(cfg['threshold_policy'])}`; frozen probability threshold: **{info['threshold']:.2f}** (logit {info['logit']:.4f})
- Claim: "risk below threshold" holds when probability < threshold.
- At the threshold on {info['sel_data']}: accuracy {sel['accuracy']:.3f}, precision {sel['precision']:.3f}, recall {sel['recall']:.3f}

## Test-set results (computed once, after freezing)
| Metric | Value |
|---|---|
| Accuracy | {t['accuracy']:.3f} |
| Precision (high risk) | {t['precision']:.3f} |
| Recall (high risk) | {t['recall']:.3f} |
| F1 | {t['f1']:.3f} |
| ROC AUC | {t['auc']:.3f} |

Confusion matrix (test): TP {t['tp']}, FP {t['fp']}, TN {t['tn']}, FN {t['fn']}

## Notes
- The threshold is part of the circuit: changing it means recompiling, regenerating keys and rerunning tests and benchmarks for this domain.
""", encoding="utf-8")


def run(domain: str, mode_arg: str, force: bool) -> None:
    all_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = all_cfg[domain]
    ckpt = ROOT / "model" / "checkpoints" / domain
    ckpt.mkdir(parents=True, exist_ok=True)
    if (ckpt / "frozen.json").exists() and not force:
        sys.exit(f"{domain} is already frozen. Rerunning changes the threshold (new circuit, keys, tests, "
                 f"benchmarks). Use --force only if that is intended.")

    spec = SPECS[domain]
    excluded = cfg.get("excluded_features", [])
    numeric = [c for c in spec.numeric if c not in excluded]
    categorical = [c for c in spec.categorical if c not in excluded]
    X, y = load_domain(domain)
    X = X[numeric + categorical]
    sp = make_splits(y)

    n_val_pos = int(y[sp["val"]].sum())
    mode = mode_arg if mode_arg != "auto" else ("cv" if n_val_pos < MIN_VAL_POSITIVES else "validation")
    reason = (f"requested explicitly" if mode_arg != "auto" else
              f"validation has {n_val_pos} high-risk rows; CV is used below {MIN_VAL_POSITIVES}"
              if mode == "cv" else f"validation has {n_val_pos} high-risk rows, enough for a stable threshold")

    if mode == "validation":
        scores, best, y_sel, p_sel = select_on_validation(X, y, sp, numeric, categorical)
        fit_idx, fit_desc, sel_data = sp["train"], "the training split only", "the validation split"
    else:
        scores, best, y_sel, p_sel = select_on_cv(X, y, sp, numeric, categorical)
        fit_idx = np.sort(np.concatenate([sp["train"], sp["val"]]))
        fit_desc, sel_data = "train + validation (test untouched)", "out-of-fold predictions on train + validation"

    threshold = choose_threshold(y_sel, p_sel, cfg["threshold_policy"])
    logit = math.log(threshold / (1 - threshold))
    hidden = CANDIDATES[best]

    # Freeze: final preprocessing + model on the fit rows, written BEFORE the test set is touched.
    prep = Preprocessor(numeric, categorical).fit(X.iloc[fit_idx])
    model = fit_model(prep.transform(X.iloc[fit_idx]), y[fit_idx], hidden)
    input_dim = len(prep.feature_names)
    torch.save({"hidden": hidden, "input_dim": input_dim, "state_dict": model.state_dict()}, ckpt / "model.pt")
    (ckpt / "preprocessor.json").write_text(json.dumps(prep.to_dict(), indent=2), encoding="utf-8")
    frozen = {"candidate": best, "hidden": hidden, "threshold": threshold, "threshold_logit": logit,
              "mode": mode, "scores": scores, "seed": SEED, "input_dim": input_dim}
    (ckpt / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    cfg["features"] = feature_schema(X.iloc[fit_idx], numeric, categorical)
    cfg["model"] = {"candidate": best, "hidden": hidden, "input_dim": input_dim,
                    "checkpoint": f"model/checkpoints/{domain}/model.pt",
                    "preprocessor": f"model/checkpoints/{domain}/preprocessor.json"}
    cfg["threshold"] = {"probability": threshold, "logit": logit, "policy": cfg["threshold_policy"],
                        "claim_holds_when": "probability < threshold"}
    cfg["frozen"] = True
    CONFIG_PATH.write_text(json.dumps(all_cfg, indent=2), encoding="utf-8")

    # Test set: evaluated exactly once.
    p_test = predict_proba(model, prep.transform(X.iloc[sp["test"]]))
    test = compute_metrics(y[sp["test"]], p_test, threshold)

    missing = {}
    if domain == "medical":
        missing = {c: int(X[c].isna().sum()) for c in numeric if X[c].isna().any()}
    info = {"n": len(y), "positives": int(y.sum()), "sizes": {k: len(v) for k, v in sp.items()},
            "excluded": excluded, "fit_desc": fit_desc, "mode": mode, "mode_reason": reason,
            "scores": scores, "best": best, "threshold": threshold, "logit": logit,
            "sel_data": sel_data, "selection_metrics": compute_metrics(y_sel, p_sel, threshold),
            "test": test, "missing": missing}
    report = ROOT / "model" / "reports" / f"accuracy_report_{domain}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    write_report(report, cfg, info)
    print(f"[{domain}] selected={best} mode={mode} threshold={threshold:.2f}")
    print(f"[{domain}] test accuracy={test['accuracy']:.3f} precision={test['precision']:.3f} recall={test['recall']:.3f}")
    print(f"Report: {report}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=sorted(SPECS), required=True)
    ap.add_argument("--selection", choices=["auto", "validation", "cv"], default="auto")
    ap.add_argument("--force", action="store_true", help="overwrite a frozen domain (changes the circuit)")
    a = ap.parse_args()
    run(a.domain, a.selection, a.force)
