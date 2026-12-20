"""Phase 1 tests: splits, leakage-safe preprocessing, Pima missing values, threshold policy."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from data_prep import Preprocessor, load_medical, make_splits  # noqa: E402
from metrics import choose_threshold, rates  # noqa: E402


def test_splits_are_disjoint_stratified_and_sized():
    y = np.array([1] * 300 + [0] * 700)
    sp = make_splits(y)
    assert sum(len(v) for v in sp.values()) == 1000
    assert len(set(sp["train"]) | set(sp["val"]) | set(sp["test"])) == 1000
    assert (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (700, 150, 150)
    for k in sp:
        assert abs(y[sp[k]].mean() - 0.3) < 0.02


def test_preprocessor_uses_fit_data_only():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "c": ["x", "y", "x"]})
    other = pd.DataFrame({"a": [100.0, 200.0], "c": ["x", "z"]})
    p = Preprocessor(["a"], ["c"]).fit(train)
    assert p.mean["a"] == pytest.approx(2.0)  # not influenced by `other`
    out = p.transform(other)
    assert out.shape == (2, 3)  # a, c=x, c=y
    assert out[1, 1:].tolist() == [0.0, 0.0]  # unseen category -> all zeros


def test_preprocessor_json_roundtrip():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "c": ["x", "y", "x"]})
    p = Preprocessor(["a"], ["c"]).fit(df)
    q = Preprocessor.from_dict(p.to_dict())
    assert np.allclose(p.transform(df), q.transform(df))


def test_pima_zeros_become_missing(tmp_path):
    rows = [[1, 0, 70, 20, 0, 30.5, 0.5, 30, 0]] * 767 + [[2, 120, 0, 0, 100, 0.0, 0.3, 40, 1]]
    f = tmp_path / "pima.csv"
    pd.DataFrame(rows).to_csv(f, header=False, index=False)
    X, y = load_medical(f)
    assert X["glucose"].isna().sum() == 767 and X["blood_pressure"].isna().sum() == 1
    assert X["pregnancies"].eq(0).sum() == 0 and y.sum() == 1  # pregnancies zero is real; not touched


def test_min_recall_policy_meets_target():
    rng = np.random.default_rng(0)
    y = np.array([1] * 100 + [0] * 200)
    p = np.clip(np.where(y == 1, rng.normal(0.65, 0.2, 300), rng.normal(0.35, 0.2, 300)), 0, 1)
    t = choose_threshold(y, p, {"method": "min_recall", "target": 0.8})
    assert rates(y, p, t)["recall"] >= 0.8


def test_unknown_policy_raises():
    with pytest.raises(ValueError):
        choose_threshold(np.array([0, 1]), np.array([0.2, 0.8]), {"method": "nope"})
