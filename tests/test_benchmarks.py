"""Phase 6 harness tests on a SYNTHETIC domain (real circuits, real timings, insecure test SRS).

These check the plumbing (files, rows, failure recording, CSV/JSON consistency, charts, output guard), not performance values."""
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for sub in ("model", "circuit", "benchmarks"):
    sys.path.insert(0, str(ROOT / sub))
import make_charts  # noqa: E402
import run_benchmarks as rb  # noqa: E402
from circuit_io import raw_circuit_inputs  # noqa: E402
from data_prep import Preprocessor  # noqa: E402


def synthetic_data():
    rng = np.random.default_rng(5)
    n = 120
    df = pd.DataFrame({"a": rng.normal(30, 10, n).round(1), "b": rng.normal(2000, 900, n).clip(100, 6000).round(),
                       "c": rng.choice(["x", "y", "z"], n)})
    prep = Preprocessor(["a", "b"], ["c"]).fit(df)
    d = len(prep.feature_names)
    layers = [(rng.normal(0, 0.4, (1, d)), np.array([-0.3]))]
    return {"prep": prep, "layers_std": layers, "X_raw": raw_circuit_inputs(prep, df), "X_std": prep.transform(df),
            "y_fit": rng.integers(0, 2, n), "t": -0.2, "shipped_scales": (6, 18)}


def fake_trainer(X_std, y, hidden):
    rng, sizes, layers = np.random.default_rng(7), [X_std.shape[1]] + hidden + [1], []
    for i in range(len(sizes) - 1):
        layers.append((rng.normal(0, 0.3, (sizes[i + 1], sizes[i])), np.zeros(sizes[i + 1])))
    return layers


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    rows = []
    rb.run_domain("synth", synthetic_data(), fake_trainer, ["model_size", "precision"], ["logreg", "nn_8"],
                  ([5, 6], [18]), 2, out / "circuits", out / "cache", True, False, rows.append)
    meta = {"environment": rb.environment(), "args": {}, "repeats": 2}
    rb.write_results(out / "results", rows, meta)
    return {"rows": rows, "out": out}


def test_rows_cover_both_axes_and_record_status(run):
    rows = run["rows"]
    assert {r["axis"] for r in rows} == {"model_size", "precision"}
    assert len(rows) == 2 + 2
    for r in rows:
        assert r["status"] == "ok" or r["status"].startswith("failed:"), r["status"]
    logreg = next(r for r in rows if r["axis"] == "model_size" and r["variant"] == "logreg")
    assert logreg["status"] == "ok" and logreg["n_params"] == len(synthetic_data()["prep"].feature_names) + 1


def test_ok_rows_have_real_measurements(run):
    ok = [r for r in run["rows"] if r["status"] == "ok"]
    assert ok
    for r in ok:
        assert len(r["raw"]["prove_s"]) == 2 and len(r["raw"]["verify_s"]) >= 5
        assert all(x > 0 for x in r["raw"]["prove_s"] + r["raw"]["verify_s"])
        assert r["proof_json_bytes"] > 0 and r["pk_bytes"] > 0 and r["vk_bytes"] > 0 and r["logrows"] >= 8
        assert r["srs_source"].endswith("INSECURE_LOCAL_TEST_SRS")  # insecure SRS is always labelled


def test_variant_files_stay_under_benchmarks_dir(run):
    ok = next(r for r in run["rows"] if r["status"] == "ok")
    vdir = run["out"] / "circuits" / "synth" / ok["variant"]
    for f in ["model.onnx", "model_score.onnx", "settings.json", "model.compiled", "pk.key", "vk.key", "kzg.srs"]:
        assert (vdir / f).exists(), f


def test_output_guard_refuses_shipped_and_test_circuit_dirs():
    for bad in [ROOT / "circuit" / "financial", ROOT / "circuit" / "financial" / "x", ROOT / "tests" / "circuits" / "medical" / "v"]:
        with pytest.raises(ValueError):
            rb.guard_output_dir(bad)
    rb.guard_output_dir(ROOT / "benchmarks" / "circuits" / "financial" / "logreg")


def test_csv_matches_json_raw_measurements(run):
    doc = json.loads((run["out"] / "results" / "benchmark_results.json").read_text())
    with open(run["out"] / "results" / "benchmark_results.csv") as f:
        table = list(csv.DictReader(f))
    assert len(table) == len(doc["rows"])
    for jr, cr in zip(doc["rows"], table):
        if jr["status"] == "ok":
            assert float(cr["prove_median_s"]) == pytest.approx(statistics.median(jr["raw"]["prove_s"]))
    assert doc["metadata"]["environment"]["ezkl"]


def test_charts_are_produced(run):
    made = make_charts.make_all(run["out"] / "results")
    assert {p.name for p in made} >= {"fig_model_size.png", "fig_precision.png", "fig_circuit_size.png"}
    assert all(p.stat().st_size > 1000 for p in made)


def test_failures_are_recorded_not_hidden(tmp_path):
    rows = []
    data = synthetic_data()
    data["shipped_scales"] = (6, 18)
    rb.run_domain("synth", data, fake_trainer, ["precision"], [], ([6], [30]), 2, tmp_path / "c", tmp_path / "s", True, False, rows.append)
    assert len(rows) == 1 and rows[0]["status"].startswith("failed:")  # (6, 30) overflows the comparison range
    assert "raw" not in rows[0] or not rows[0].get("raw")
