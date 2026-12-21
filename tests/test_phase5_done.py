"""Phase 5 gate: the frontend follows the architecture rules, and its own test suite passes (when Node is available)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FE = ROOT / "frontend"
SRC = FE / "src"


def sources():
    return {p: p.read_text() for p in SRC.rglob("*") if p.suffix in {".js", ".jsx"} and "test" not in p.parts}


def test_expected_structure_exists():
    for f in ["package.json", "vite.config.js", "index.html", "src/App.jsx", "src/api/localService.js", "src/api/verifier.js",
              "src/components/DomainSelector.jsx", "src/components/InputForm.jsx", "src/components/ProofStatus.jsx",
              "src/components/ResultCard.jsx", "src/components/ProofConsole.jsx", "src/pages/Home.jsx"]:
        assert (FE / f).exists(), f


def test_frontend_does_not_import_the_domain_config_or_use_forbidden_libs():
    pkg = json.loads((FE / "package.json").read_text())
    deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    assert not {d for d in deps if d in {"next", "redux", "@reduxjs/toolkit"}}, "no Next.js / Redux"
    for path, text in sources().items():
        assert "domains.json" not in text, f"{path} must fetch config from the local service instead"


def test_verifier_client_never_touches_the_raw_record():
    verifier = (SRC / "api" / "verifier.js").read_text()
    assert "localService" not in verifier and "record" not in verifier.replace("raw record", "")
    local = (SRC / "api" / "localService.js").read_text()
    assert "127.0.0.1:5001" in local and "5002" not in local  # the record's only destination is the local prover
    assert "127.0.0.1:5002" in verifier and "5001" not in verifier


def test_result_card_has_three_distinct_states():
    card = (SRC / "components" / "ResultCard.jsx").read_text()
    for token in ["invalid", "holds", "fails", "Invalid proof", "Verified"]:
        assert token in card


def test_local_prover_unreachable_state_exists():
    assert "Local prover not reachable on this device" in (SRC / "pages" / "Home.jsx").read_text()


@pytest.mark.skipif(shutil.which("npx") is None or not (FE / "node_modules").exists(), reason="run `npm install` in frontend/")
def test_frontend_unit_tests_pass():
    r = subprocess.run(["npx", "vitest", "run"], cwd=FE, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-1000:]
