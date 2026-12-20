"""Phase 1 completion gate: config, frozen artifacts, reports and git hygiene agree."""
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = {"financial": 1000, "medical": 768}  # expected dataset rows


@pytest.fixture(scope="module")
def cfg():
    return json.loads((ROOT / "config" / "domains.json").read_text())


@pytest.mark.parametrize("domain,rows", DOMAINS.items())
def test_domain_is_complete(cfg, domain, rows):
    c = cfg[domain]
    assert c["frozen"] is True
    assert c["features"] and c["model"] and c["threshold"]
    t = c["threshold"]["probability"]
    assert 0 < t < 1
    for key in ["claim_text_holds", "claim_text_fails", "disclaimer", "circuit_dir"]:
        assert c[key], key
    assert not {f["name"] for f in c["features"]} & set(c.get("excluded_features", []))

    ckpt = ROOT / "model" / "checkpoints" / domain
    for name in ["model.pt", "preprocessor.json", "frozen.json"]:
        assert (ckpt / name).exists(), name
    frozen = json.loads((ckpt / "frozen.json").read_text())
    prep = json.loads((ckpt / "preprocessor.json").read_text())
    assert frozen["threshold"] == pytest.approx(t)
    assert c["model"]["input_dim"] == frozen["input_dim"] == len(prep["feature_names"])

    report = (ROOT / "model" / "reports" / f"accuracy_report_{domain}.md").read_text()
    for heading in ["## Data and splits", "## Selection", "## Test-set results", "## Data source and licence"]:
        assert heading in report, heading
    sizes = [int(x) for x in re.search(r"train (\d+), validation (\d+), test (\d+)", report).groups()]
    assert sum(sizes) == rows
    shown = float(re.search(r"frozen probability threshold: \*\*([0-9.]+)\*\*", report).group(1))
    assert shown == pytest.approx(t, abs=0.005)


def test_git_hygiene():
    if not (ROOT / ".git").exists():
        pytest.skip("no git repository")
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    bad = [f for f in files
           if (f.startswith("model/data/") and not f.endswith(".gitkeep"))
           or (f.endswith((".key", ".srs")) and f not in {"circuit/financial/vk.key", "circuit/medical/vk.key"}) or Path(f).name == ".env" or ".venv/" in f]
    assert not bad, bad
