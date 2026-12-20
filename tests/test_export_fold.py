"""Phase 2 step 1 tests: folding standardisation into the first layer is exact; ONNX files behave as specified."""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from circuit_io import raw_circuit_inputs  # noqa: E402
from data_prep import Preprocessor  # noqa: E402
from export_onnx import build_onnx, fold_standardisation  # noqa: E402


@pytest.fixture()
def fitted():
    rng = np.random.default_rng(3)
    n = 200
    df = pd.DataFrame({"big": rng.normal(3000, 2800, n), "small": rng.normal(2.0, 0.5, n),
                       "cat": rng.choice(["a", "b", "c"], n)})
    df.loc[::17, "small"] = np.nan  # exercises imputation
    return df, Preprocessor(["big", "small"], ["cat"]).fit(df)


@pytest.mark.parametrize("hidden", [[], [5]])
def test_fold_is_exact_and_onnx_matches(tmp_path, fitted, hidden):
    df, prep = fitted
    rng = np.random.default_rng(4)
    d = len(prep.feature_names)
    sizes = [d] + hidden + [1]
    layers = [(rng.normal(0, 0.5, (sizes[i + 1], sizes[i])), rng.normal(0, 0.3, sizes[i + 1])) for i in range(len(sizes) - 1)]

    x_std, x_raw = prep.transform(df).astype(np.float64), raw_circuit_inputs(prep, df).astype(np.float64)
    ref = x_std
    for i, (w, b) in enumerate(layers):
        ref = ref @ w.T + b
        if i < len(layers) - 1:
            ref = np.maximum(ref, 0)

    w0, b0 = fold_standardisation(*layers[0], prep)
    folded = [(w0, b0)] + layers[1:]
    out = x_raw
    for i, (w, b) in enumerate(folded):
        out = out @ w.T + b
        if i < len(folded) - 1:
            out = np.maximum(out, 0)
    assert np.allclose(out, ref, atol=1e-6)  # folding is exact in float64

    t = float(np.median(ref))
    build_onnx(folded, t, True, tmp_path / "s.onnx")
    build_onnx(folded, t, False, tmp_path / "c.onnx")
    ss, sc = ort.InferenceSession(str(tmp_path / "s.onnx")), ort.InferenceSession(str(tmp_path / "c.onnx"))
    assert [o.name for o in ss.get_outputs()] == ["score", "claim"]
    assert [o.name for o in sc.get_outputs()] == ["claim"]  # shipped circuit exposes only the claim
    x32 = x_raw.astype(np.float32)
    for r, expect in zip(x32[:50], ref[:50, 0]):
        score, claim = ss.run(None, {"input": r[None, :]})
        assert abs(float(score[0, 0]) - expect) < 1e-2
        assert float(claim[0, 0]) == float(expect < t) or abs(expect - t) < 1e-2
        assert sc.run(None, {"input": r[None, :]})[0][0, 0] == claim[0, 0]
