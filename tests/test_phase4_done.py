"""Phase 4 completion gate on the REAL artifacts: proofs made by the local service are verified by the verifier API,
with the claim derived from the proof; invalid, cross-domain, tampered and altered-weights proofs are rejected."""
import copy
import json
import shutil
import sys
from pathlib import Path

import ezkl
import numpy as np
import onnx
import pytest
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "client", ROOT / "model"):
    sys.path.insert(0, str(p))
import infer_and_prove as ip  # noqa: E402
from server.app import create_app  # noqa: E402

import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("zk_compile", ROOT / "circuit" / "compile.py")
zk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zk)

DOMAINS = ["financial", "medical"]


@pytest.fixture(scope="module")
def cfg():
    return json.loads((ROOT / "config" / "domains.json").read_text())


@pytest.fixture(scope="module")
def client(cfg):
    return create_app(cfg).test_client()


@pytest.fixture(scope="module")
def proofs(cfg):
    """{domain: [(sample name, payload, expected claim)]} produced exactly as the local service does."""
    out = {}
    for d in DOMAINS:
        assets = ip.load_assets(d, cfg[d])
        rows = []
        for f in sorted((ROOT / "client" / "sample_records" / d).glob("*.json")):
            payload, info = ip.prove_record(assets, json.loads(f.read_text()))
            rows.append((f.stem, payload, info["claim"]))
        out[d] = rows
    return out


def body(payload):
    return {"domain": payload["domain"], "proof": payload["proof"], "public_output": payload["public_output"]}


@pytest.mark.parametrize("d", DOMAINS)
def test_real_proofs_verify_and_claims_are_derived(d, client, cfg, proofs):
    seen = set()
    for name, payload, expected in proofs[d]:
        r = client.post("/verify", json=body(payload))
        assert r.status_code == 200, name
        res = r.get_json()
        assert res["valid"] is True and res["claim_holds"] is bool(expected), name
        assert res["claim"] == (cfg[d]["claim_text_holds"] if expected else cfg[d]["claim_text_fails"])
        seen.add(expected)
    assert seen == {0, 1}, "should see both a verified-holds and a verified-fails result"


@pytest.mark.parametrize("d,other", [("financial", "medical"), ("medical", "financial")])
def test_cross_domain_proof_is_invalid(d, other, client, proofs):
    payload = proofs[d][0][1]
    r = client.post("/verify", json={**body(payload), "domain": other}).get_json()
    assert r == {"valid": False, "claim_holds": None, "claim": None}


@pytest.mark.parametrize("d", DOMAINS)
def test_tampering_is_rejected(d, client, proofs):
    payload = copy.deepcopy(proofs[d][0][1])
    flipped = copy.deepcopy(payload)
    flipped["proof"]["proof"][10] ^= 1
    assert client.post("/verify", json=body(flipped)).get_json()["valid"] is False
    lying = copy.deepcopy(payload)
    bit = "00" * 32 if payload["public_output"][0][0].startswith("01") else "01" + "00" * 31
    lying["public_output"] = [[bit]]
    assert client.post("/verify", json=body(lying)).get_json() == {"valid": False, "claim_holds": None, "claim": None}
    edited = copy.deepcopy(payload)
    edited["proof"]["instances"] = [[bit]]
    edited["public_output"] = [[bit]]
    assert client.post("/verify", json=body(edited)).get_json()["valid"] is False


@pytest.mark.parametrize("d", DOMAINS)
def test_extra_fields_and_raw_records_get_400(d, client, proofs):
    b = body(proofs[d][0][1])
    assert client.post("/verify", json={**b, "record": {"x": 1}}).status_code == 400
    assert client.post("/verify", json={**b, "claim": "holds"}).status_code == 400
    assert client.post("/verify", json={**b, "domain": "nope"}).status_code == 400


@pytest.mark.parametrize("d", DOMAINS)
def test_altered_weights_proof_fails_under_the_real_vk(d, client, cfg, proofs):
    cdir = ROOT / cfg[d]["circuit_dir"]
    meta = json.loads((cdir / "circuit_meta.json").read_text())
    alt_dir = ROOT / "tests" / "circuits" / d / "altered"  # never inside circuit/<domain>/
    shutil.rmtree(alt_dir, ignore_errors=True)
    alt_dir.mkdir(parents=True)
    m = onnx.load(str(cdir / "model.onnx"))
    w0 = next(i for i in m.graph.initializer if i.name == "W0")
    arr = numpy_helper.to_array(w0).copy()
    arr[0, 0] += 0.01  # small: raw-unit inputs are large, a big change would overflow the comparison range
    w0.CopyFrom(numpy_helper.from_array(arr, "W0"))
    onnx.save(m, str(alt_dir / "alt.onnx"))
    shutil.copy(cdir / "kzg.srs", alt_dir / "kzg.srs")
    zk.build_circuit(alt_dir / "alt.onnx", alt_dir, "", (meta["input_scale"], meta["param_scale"]), meta["logrows"],
                     alt_dir / "kzg.srs", False)
    assets = ip.load_assets(d, cfg[d])
    sample = json.loads(sorted((ROOT / "client" / "sample_records" / d).glob("*.json"))[0].read_text())
    x = ip.record_to_input(assets, ip.validate_record(cfg[d], sample))
    ezkl.gen_witness(json.dumps({"input_data": [[float(v) for v in x]]}), str(alt_dir / "model.compiled"),
                     str(alt_dir / "w.json"), str(alt_dir / "vk.key"), str(alt_dir / "kzg.srs"))
    ezkl.prove(str(alt_dir / "w.json"), str(alt_dir / "model.compiled"), str(alt_dir / "pk.key"), str(alt_dir / "p.json"), str(alt_dir / "kzg.srs"))
    proof = json.loads((alt_dir / "p.json").read_text())
    own = ezkl.verify(str(alt_dir / "p.json"), str(alt_dir / "settings.json"), str(alt_dir / "vk.key"), str(alt_dir / "kzg.srs"))
    assert own, "the altered circuit's proof must be valid under ITS OWN key (otherwise this test proves nothing)"
    r = client.post("/verify", json={"domain": d, "proof": proof, "public_output": proof["instances"]}).get_json()
    assert r == {"valid": False, "claim_holds": None, "claim": None}


def test_verifier_has_no_raw_record_route(client):
    rules = {r.rule for r in client.application.url_map.iter_rules()}
    assert rules == {"/verify", "/static/<path:filename>"}
