"""Phase 3 completion gate on the REAL artifacts: every sample record in either domain yields a valid proof and claim,
entirely through the local service, and nothing but { domain, proof, public_output } comes back."""
import json
import sys
from pathlib import Path

import ezkl
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client"))
sys.path.insert(0, str(ROOT / "model"))
import infer_and_prove as ip  # noqa: E402
import local_service as ls  # noqa: E402


@pytest.fixture(scope="module")
def service():
    cfg = json.loads((ROOT / "config" / "domains.json").read_text())
    return cfg, ls.create_app(cfg).test_client()


@pytest.mark.parametrize("domain", ["financial", "medical"])
def test_samples_prove_and_verify(domain, service, tmp_path):
    cfg_all, client = service
    cfg = cfg_all[domain]
    files = sorted((ROOT / "client" / "sample_records" / domain).glob("*.json"))
    assert len(files) >= 3, "need at least 3 sample records per domain"
    assets = ip.load_assets(domain, cfg)
    cdir = ROOT / cfg["circuit_dir"]
    claims = set()
    for f in files:
        rec = json.loads(f.read_text())
        r = client.post("/predict-and-prove", json={"domain": domain, "record": rec})
        assert r.status_code == 200, f.name
        body = r.get_json()
        assert set(body) == {"domain", "proof", "public_output"} and body["domain"] == domain
        p = tmp_path / f"{f.stem}.json"
        p.write_text(json.dumps(body["proof"]))
        assert ezkl.verify(str(p), str(cdir / "settings.json"), str(cdir / "vk.key"), str(cdir / "kzg.srs")), f.name
        x = ip.record_to_input(assets, ip.validate_record(cfg, rec))
        expected = int(assets.session.run(["claim"], {"input": x[None, :].astype(np.float32)})[0][0, 0])
        claim = ip.claim_from_instances(body["public_output"])
        assert claim == expected, f"{f.name}: circuit claim differs from the float model"
        claims.add(claim)
    assert claims == {0, 1}, "samples should show both outcomes (claim holds and claim fails)"


@pytest.mark.parametrize("domain", ["financial", "medical"])
def test_samples_are_valid_and_privacy_safe(domain):
    cfg = json.loads((ROOT / "config" / "domains.json").read_text())[domain]
    for f in (ROOT / "client" / "sample_records" / domain).glob("*.json"):
        ip.validate_record(cfg, json.loads(f.read_text()))
