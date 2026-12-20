"""Phase 2 completion gate: both shipped circuits and both test-only variants exist, are configured as designed,
and the full-test-set comparison is documented."""
import json
import re
from pathlib import Path

import onnx
import pytest

ROOT = Path(__file__).resolve().parents[1]
TEST_SIZES = {"financial": 150, "medical": 116}


@pytest.mark.parametrize("domain", ["financial", "medical"])
def test_phase2_domain_complete(domain):
    cdir, tdir = ROOT / "circuit" / domain, ROOT / "tests" / "circuits" / domain
    for f in ["model.onnx", "settings.json", "model.compiled", "pk.key", "vk.key", "kzg.srs", "circuit_meta.json"]:
        assert (cdir / f).exists(), f"circuit/{domain}/{f}"
    for f in ["model_score.onnx", "score_settings.json", "score_model.compiled", "score_pk.key", "score_vk.key"]:
        assert (tdir / f).exists(), f"tests/circuits/{domain}/{f}"
    # the test-only variant never lives in circuit/<domain>/
    assert not any(p.name.startswith("score_") or p.name == "model_score.onnx" for p in cdir.iterdir())

    meta = json.loads((cdir / "circuit_meta.json").read_text())
    assert meta["srs_source"] == "ezkl_public_srs", "shipped circuit must use the real public SRS"
    frozen = json.loads((ROOT / "model" / "checkpoints" / domain / "frozen.json").read_text())
    assert meta["threshold_logit"] == pytest.approx(frozen["threshold_logit"])

    shipped = json.loads((cdir / "settings.json").read_text())
    ra = shipped["run_args"]
    assert (ra["input_visibility"], ra["param_visibility"], ra["output_visibility"]) == ("Private", "Fixed", "Public")
    assert shipped["model_output_scales"] == [0], "shipped circuit must expose exactly one output: the claim bit"
    assert [o.name for o in onnx.load(str(cdir / "model.onnx")).graph.output] == ["claim"]

    score = json.loads((tdir / "score_settings.json").read_text())
    assert [o.name for o in onnx.load(str(tdir / "model_score.onnx")).graph.output] == ["score", "claim"]
    assert len(score["model_output_scales"]) == 2
    keys = ("input_scale", "param_scale", "logrows")
    assert [shipped["run_args"][k] for k in keys] == [score["run_args"][k] for k in keys]

    report = (ROOT / "model" / "reports" / f"circuit_report_{domain}.md").read_text()
    m = re.search(r"Claim agreement: (\d+) of (\d+)", report)
    assert m and int(m.group(2)) == TEST_SIZES[domain], "comparison must cover the full test split"
    assert "Max absolute error" in report and "Proof sample" in report
    mismatch_rows = re.findall(r"^\| (\d+) \|", report.split("## Decisions")[1].split("## Records closest")[0], re.M)
    assert len(mismatch_rows) == int(m.group(2)) - int(m.group(1)), "every mismatch must be listed"
