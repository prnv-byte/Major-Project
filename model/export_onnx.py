"""Phase 2, step 1: export each frozen model to ONNX with standardisation folded into the first layer.

Run from the project root:
    python model/export_onnx.py --domain financial
    python model/export_onnx.py --domain medical

Writes:
    circuit/<domain>/model.onnx                  shipped circuit: output = claim bit only
    tests/circuits/<domain>/model_score.onnx     test-only variant: outputs score (logit) and claim bit

Claim bit = 1 when logit < threshold logit, i.e. probability < threshold ("risk is below the threshold").
Both files share identical weights; they differ only in their outputs.
Then checks, in float and before any quantisation, that the ONNX models match the original PyTorch model.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from circuit_io import raw_circuit_inputs
from data_prep import ROOT, Preprocessor, load_domain, make_splits


def fold_standardisation(weight: np.ndarray, bias: np.ndarray, prep: Preprocessor):
    """Fold (x - mean) / std into the first layer so it can take raw-unit numeric inputs.

    weight is (out, in); the first len(prep.numeric) input columns are numeric, the rest one-hot
    and left unchanged. Returns (W', b') with W' @ x_raw + b' == W @ x_std + b.
    """
    n = len(prep.numeric)
    mean = np.array([prep.mean[c] for c in prep.numeric], dtype=np.float64)
    std = np.array([prep.std[c] for c in prep.numeric], dtype=np.float64)
    w = weight.astype(np.float64).copy()
    w[:, :n] = weight[:, :n] / std
    b = bias.astype(np.float64) - (weight[:, :n] * (mean / std)).sum(axis=1)
    return w, b


def build_onnx(layers: list, threshold_logit: float, with_score: bool, path) -> None:
    """layers: [(W (out,in), b (out,))...]. Linear layers with ReLU between them, then a threshold compare."""
    d = layers[0][0].shape[1]
    nodes, inits, cur = [], [], "input"
    for i, (w, b) in enumerate(layers):
        out = "score" if i == len(layers) - 1 else f"z{i}"
        inits += [numpy_helper.from_array(w.T.astype(np.float32), f"W{i}"),
                  numpy_helper.from_array(b.reshape(1, -1).astype(np.float32), f"b{i}")]
        nodes += [helper.make_node("MatMul", [cur, f"W{i}"], [f"mm{i}"]),
                  helper.make_node("Add", [f"mm{i}", f"b{i}"], [out])]
        cur = out
        if i < len(layers) - 1:
            nodes.append(helper.make_node("Relu", [cur], [f"a{i}"]))
            cur = f"a{i}"
    inits.append(numpy_helper.from_array(np.full((1, 1), threshold_logit, dtype=np.float32), "threshold"))
    nodes += [helper.make_node("Less", ["score", "threshold"], ["below"]),
              helper.make_node("Cast", ["below"], ["claim"], to=TensorProto.FLOAT)]
    outputs = [helper.make_tensor_value_info("claim", TensorProto.FLOAT, [1, 1])]
    if with_score:
        outputs.insert(0, helper.make_tensor_value_info("score", TensorProto.FLOAT, [1, 1]))
    graph = helper.make_graph(nodes, "risk_claim", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, d])],
                              outputs, inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def load_frozen(domain: str):
    """Load the frozen Phase 1 artifacts: layers (W, b), preprocessor, frozen metadata."""
    import torch  # imported here so the pure-numpy helpers above can be tested without torch
    ckpt = ROOT / "model" / "checkpoints" / domain
    frozen = json.loads((ckpt / "frozen.json").read_text())
    prep = Preprocessor.from_dict(json.loads((ckpt / "preprocessor.json").read_text()))
    saved = torch.load(ckpt / "model.pt")
    sd = saved["state_dict"]
    idx = sorted(int(k.split(".")[0]) for k in sd if k.endswith(".weight"))
    layers = [(sd[f"{i}.weight"].numpy().astype(np.float64), sd[f"{i}.bias"].numpy().astype(np.float64)) for i in idx]
    return layers, prep, frozen, saved


def float_check(domain: str, claim_path, score_path, layers_std, prep, frozen, saved) -> None:
    """Compare the ONNX files with the original PyTorch model on the full test split (float, no quantisation)."""
    import onnxruntime as ort
    import torch
    from train import build_model

    X, y = load_domain(domain)
    X = X[prep.numeric + prep.categorical]
    test = make_splits(y)["test"]
    x_raw = raw_circuit_inputs(prep, X.iloc[test])
    x_std = prep.transform(X.iloc[test])
    model = build_model(saved["input_dim"], saved["hidden"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    with torch.no_grad():
        ref_logit = model(torch.from_numpy(x_std)).squeeze(1).numpy()

    sess_s = ort.InferenceSession(str(score_path))
    sess_c = ort.InferenceSession(str(claim_path))
    onnx_logit = np.array([sess_s.run(["score"], {"input": r[None, :]})[0][0, 0] for r in x_raw])
    claim_s = np.array([sess_s.run(["claim"], {"input": r[None, :]})[0][0, 0] for r in x_raw])
    claim_c = np.array([sess_c.run(["claim"], {"input": r[None, :]})[0][0, 0] for r in x_raw])
    ref_claim = (ref_logit < frozen["threshold_logit"]).astype(np.float32)

    max_diff = float(np.abs(onnx_logit - ref_logit).max())
    print(f"[{domain}] test records: {len(test)}")
    print(f"[{domain}] max |logit difference| ONNX(raw units) vs PyTorch(standardised): {max_diff:.2e}")
    print(f"[{domain}] claim mismatches vs PyTorch: score-variant {int((claim_s != ref_claim).sum())}, "
          f"shipped {int((claim_c != ref_claim).sum())}")
    print(f"[{domain}] claim=1 (risk below threshold) on {int(claim_c.sum())} of {len(test)} test records")
    if max_diff > 1e-3 or (claim_s != ref_claim).any() or (claim_c != ref_claim).any():
        raise SystemExit(f"[{domain}] FLOAT CHECK FAILED: export does not match the original model")


def run(domain: str) -> None:
    layers_std, prep, frozen, saved = load_frozen(domain)
    w0, b0 = fold_standardisation(layers_std[0][0], layers_std[0][1], prep)
    layers = [(w0, b0)] + layers_std[1:]
    claim_path = ROOT / "circuit" / domain / "model.onnx"
    score_path = ROOT / "tests" / "circuits" / domain / "model_score.onnx"
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    score_path.parent.mkdir(parents=True, exist_ok=True)
    build_onnx(layers, frozen["threshold_logit"], with_score=False, path=claim_path)
    build_onnx(layers, frozen["threshold_logit"], with_score=True, path=score_path)
    print(f"[{domain}] wrote {claim_path.relative_to(ROOT)} and {score_path.relative_to(ROOT)}")
    float_check(domain, claim_path, score_path, layers_std, prep, frozen, saved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["financial", "medical"], required=True)
    run(ap.parse_args().domain)
