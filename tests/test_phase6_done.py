"""Phase 6 gate on the REAL benchmark results: the files exist, cover both domains and both axes, were produced by
run_benchmarks.py (CSV statistics recompute from the raw repeats in the JSON), and no benchmark file touched circuit/."""
import csv
import json
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
SHIPPED_FILES = {"model.onnx", "settings.json", "model.compiled", "pk.key", "vk.key", "kzg.srs", "circuit_meta.json"}


@pytest.fixture(scope="module")
def doc():
    path = RES / "benchmark_results.json"
    if not path.exists():
        pytest.fail("run python benchmarks/run_benchmarks.py first")
    return json.loads(path.read_text())


def test_metadata_records_the_environment(doc):
    env = doc["metadata"]["environment"]
    for key in ["ezkl", "python", "cpu", "platform", "timestamp_utc"]:
        assert env.get(key), key
    assert "finished_utc" in doc["metadata"], "the run did not finish; rerun it"


@pytest.mark.parametrize("domain", ["financial", "medical"])
def test_both_axes_are_covered_for_each_domain(doc, domain):
    rows = [r for r in doc["rows"] if r["domain"] == domain]
    size_ok = [r for r in rows if r["axis"] == "model_size" and r["status"] == "ok"]
    prec_ok = [r for r in rows if r["axis"] == "precision" and r["status"] == "ok"]
    assert any(r["variant"] == "logreg" for r in size_ok), "the frozen logistic regression must be benchmarked"
    assert len(size_ok) >= 2 and len(prec_ok) >= 4
    for r in rows:
        assert r["status"] == "ok" or r["status"].startswith("failed:"), r["status"]


def test_numbers_come_from_the_raw_repeats(doc):
    with open(RES / "benchmark_results.csv") as f:
        table = list(csv.DictReader(f))
    assert len(table) == len(doc["rows"])
    repeats = doc["metadata"]["repeats"]
    for jr, cr in zip(doc["rows"], table):
        assert (jr["domain"], jr["variant"], jr["axis"]) == (cr["domain"], cr["variant"], cr["axis"])
        if jr["status"] != "ok":
            continue
        assert len(jr["raw"]["prove_s"]) == repeats and len(jr["raw"]["verify_s"]) >= 5
        assert float(cr["prove_median_s"]) == pytest.approx(statistics.median(jr["raw"]["prove_s"]))
        assert float(cr["verify_median_s"]) == pytest.approx(statistics.median(jr["raw"]["verify_s"]))
        assert int(cr["proof_json_bytes"]) == jr["proof_json_bytes"] > 0
        assert "INSECURE" not in jr["srs_source"], "reported benchmarks must use the real public SRS"


def test_shipped_circuit_directories_are_untouched():
    for d in ["financial", "medical"]:
        names = {p.name for p in (ROOT / "circuit" / d).iterdir()}
        assert names == SHIPPED_FILES, names ^ SHIPPED_FILES


def test_charts_exist():
    for name in ["fig_model_size.png", "fig_precision.png", "fig_circuit_size.png"]:
        assert (RES / name).stat().st_size > 1000, name
