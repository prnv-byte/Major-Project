"""Phase 3 tests: validation, the local service's guards, privacy properties, and a real proof round trip.

Uses a SYNTHETIC domain (real compiled circuit, insecure test SRS), so it runs without the real artifacts."""
import importlib.util
import json
import logging
import shutil
import sys
from pathlib import Path

import ezkl
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "client"))
from circuit_io import raw_circuit_inputs  # noqa: E402
from data_prep import Preprocessor  # noqa: E402
from export_onnx import build_onnx  # noqa: E402
import infer_and_prove as ip  # noqa: E402
import local_service as ls  # noqa: E402

spec = importlib.util.spec_from_file_location("zk_compile", ROOT / "circuit" / "compile.py")
zk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zk)

ORIGIN = "http://localhost:5173"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("svc")
    rng = np.random.default_rng(1)
    n = 150
    df = pd.DataFrame({"a": rng.normal(30, 10, n).round(1), "b": rng.normal(2000, 900, n).clip(100, 6000).round(),
                       "c": rng.choice(["x", "y", "z"], n)})
    prep = Preprocessor(["a", "b"], ["c"]).fit(df)
    w = rng.normal(0, 0.3, len(prep.feature_names)); w[:2] /= [10, 900]
    b = -0.5 - w[0] * 30 - w[1] * 2000
    layers, t = [(w.reshape(1, -1), np.array([b]))], -0.2
    X = raw_circuit_inputs(prep, df)

    claim, score = root / "m.onnx", root / "ms.onnx"
    build_onnx(layers, t, False, claim); build_onnx(layers, t, True, score)
    cdir = root / "circuit" / "synth"
    zk.compile_circuits(claim, score, X, t, cdir, root / "tests" / "circuits" / "synth", insecure=True,
                        pairs=[(6, 18)], n_hard=30, n_random=20)
    shutil.copy(claim, cdir / "model.onnx")
    (root / "model" / "checkpoints" / "synth").mkdir(parents=True)
    (root / "model" / "checkpoints" / "synth" / "preprocessor.json").write_text(json.dumps(prep.to_dict()))
    cfg = {"synth": {"name": "synth", "display_name": "Synthetic", "frozen": True, "circuit_dir": "circuit/synth",
                     "model": {"preprocessor": "model/checkpoints/synth/preprocessor.json"},
                     "threshold": {"probability": 0.45, "logit": t},
                     "features": [{"name": "a", "type": "number", "min": 5.0, "max": 70.0, "nullable": True},
                                  {"name": "b", "type": "number", "min": 100.0, "max": 6000.0},
                                  {"name": "c", "type": "category", "options": [{"value": v, "label": v} for v in "xyz"]}],
                     "claim_text_holds": "Risk is below the threshold", "claim_text_fails": "Risk is not below the threshold",
                     "disclaimer": "Demonstration only."}}
    tmp = root / "ramtmp"; tmp.mkdir()
    app = ls.create_app(cfg, root, tmp_root=tmp, allowed_origins=[ORIGIN])
    return {"app": app, "client": app.test_client(), "cfg": cfg["synth"], "tmp": tmp, "cdir": cdir, "X": X, "prep": prep}


REC = {"a": 41.5, "b": 3100, "c": "y"}


def post(env, body, **kw):
    return env["client"].post("/predict-and-prove", json=body, **kw)


def test_real_proof_round_trip(env, tmp_path):
    r = post(env, {"domain": "synth", "record": REC})
    assert r.status_code == 200
    body = r.get_json()
    assert set(body) == {"domain", "proof", "public_output"}  # exactly the verifier contract, nothing else
    assert body["public_output"] == body["proof"]["instances"]
    p = tmp_path / "proof.json"; p.write_text(json.dumps(body["proof"]))
    c = env["cdir"]
    assert ezkl.verify(str(p), str(c / "settings.json"), str(c / "vk.key"), str(c / "kzg.srs"))
    x = ip.record_to_input(ip.load_assets("synth", env["cfg"], Path(env["cdir"]).parents[1]), ip.validate_record(env["cfg"], REC))
    sess = ort.InferenceSession(str(c / "model.onnx"))
    expected = int(sess.run(["claim"], {"input": x[None, :].astype(np.float32)})[0][0, 0])
    assert ip.claim_from_instances(body["proof"]["instances"]) == expected


def test_no_record_in_proof_logs_or_disk(env, caplog):
    rec = {"a": 37.3, "b": 2468, "c": "z"}
    with caplog.at_level(logging.DEBUG):
        r = post(env, {"domain": "synth", "record": rec})
    assert r.status_code == 200
    pub = r.get_json()["proof"]["pretty_public_inputs"]
    assert pub["inputs"] == [] and pub["rescaled_inputs"] == []  # private inputs are not in the proof
    for needle in [json.dumps(rec), str(rec), "37.3", "2468"]:
        assert needle not in caplog.text
    assert list(env["tmp"].iterdir()) == [], "witness (contains private inputs) must be deleted after proving"


def test_failures_do_not_leak_or_leave_files(env, caplog, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError('Failed to run prove: ({"inputs": [["cd1c..."]]})')
    monkeypatch.setattr(ip.ezkl, "prove", boom)
    with caplog.at_level(logging.DEBUG):
        r = post(env, {"domain": "synth", "record": REC})
    assert r.status_code == 500 and r.get_json() == {"error": "proof generation failed"}
    assert "cd1c" not in caplog.text and "cd1c" not in r.get_data(as_text=True)
    assert list(env["tmp"].iterdir()) == []


@pytest.mark.parametrize("body,code", [
    ({"domain": "nope", "record": REC}, 400),
    ({"domain": "synth"}, 400),
    ({"domain": "synth", "record": REC, "extra": 1}, 400),
    ({"domain": "synth", "record": {**REC, "zzz": 1}}, 400),
    ({"domain": "synth", "record": {"a": 1.0, "c": "x"}}, 400),
    ({"domain": "synth", "record": {**REC, "c": "q"}}, 400),
    ({"domain": "synth", "record": {**REC, "b": None}}, 400),
    ({"domain": "synth", "record": {**REC, "b": True}}, 400),
    ({"domain": "synth", "record": {**REC, "b": "3100"}}, 400),
])
def test_bad_requests_rejected(env, body, code):
    assert post(env, body).status_code == code


def test_out_of_range_rejected_without_echoing_value(env):
    r = post(env, {"domain": "synth", "record": {**REC, "b": 123456.789}})
    assert r.status_code == 400 and "123456.789" not in r.get_data(as_text=True)


def test_nullable_feature_is_imputed(env):
    assert post(env, {"domain": "synth", "record": {**REC, "a": None}}).status_code == 200


def test_non_json_and_non_object_rejected(env):
    assert env["client"].post("/predict-and-prove", data="not json").status_code == 400
    assert env["client"].post("/predict-and-prove", json=[1, 2]).status_code == 400


def test_only_loopback_peers_and_hosts(env):
    assert post(env, {"domain": "synth", "record": REC}, environ_overrides={"REMOTE_ADDR": "203.0.113.9"}).status_code == 403
    assert env["client"].get("/domains", environ_overrides={"REMOTE_ADDR": "192.168.1.20"}).status_code == 403
    assert env["client"].get("/domains", headers={"Host": "evil.example"}).status_code == 403
    assert env["client"].get("/domains", headers={"Host": "127.0.0.1:5001"}).status_code == 200


def test_cors_allows_only_frontend_origin(env):
    ok = env["client"].get("/domains", headers={"Origin": ORIGIN})
    assert ok.headers["Access-Control-Allow-Origin"] == ORIGIN
    pre = env["client"].options("/predict-and-prove", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
    assert pre.status_code in (200, 204) and pre.headers["Access-Control-Allow-Origin"] == ORIGIN
    bad = post(env, {"domain": "synth", "record": REC}, headers={"Origin": "https://evil.example"})
    assert bad.status_code == 403 and "Access-Control-Allow-Origin" not in bad.headers
    assert "Access-Control-Allow-Origin" not in env["client"].get("/domains").headers


def test_domains_view_is_frontend_safe(env):
    r = env["client"].get("/domains")
    text = r.get_data(as_text=True)
    d = r.get_json()["synth"]
    assert set(d) == {"name", "display_name", "features", "claim_text_holds", "claim_text_fails", "disclaimer"}
    for forbidden in ["circuit", "kzg", "checkpoint", "preprocessor", "probability", "logit", ".key"]:
        assert forbidden not in text  # no paths, keys, or numeric threshold


def test_service_has_no_other_routes(env):
    routes = {r.rule for r in env["app"].url_map.iter_rules()}
    assert routes == {"/domains", "/predict-and-prove", "/static/<path:filename>"}


def test_service_source_binds_loopback_only():
    src = (ROOT / "client" / "local_service.py").read_text()
    assert 'host="127.0.0.1"' in src and "0.0.0.0" not in src
