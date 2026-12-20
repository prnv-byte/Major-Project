"""Phase 4 tests on two SYNTHETIC domains (real circuits, insecure test SRS).

The verifier is given a directory holding ONLY vk.key, settings.json and kzg.srs, which proves it never needs
pk.key or the model."""
import copy
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import ezkl
import numpy as np
import onnxruntime as ort
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT))
from export_onnx import build_onnx  # noqa: E402
from server.app import create_app  # noqa: E402

spec = importlib.util.spec_from_file_location("zk_compile", ROOT / "circuit" / "compile.py")
zk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zk)

D = 5
HOLDS = {"alpha": "Alpha risk is below the threshold", "beta": "Beta risk is below the threshold"}
FAILS = {"alpha": "Alpha risk is not below the threshold", "beta": "Beta risk is not below the threshold"}


def make_proof(cdir: Path, x, work: Path) -> dict:
    """Prove one raw input on a circuit directory (needs pk.key) and return the full proof-file JSON."""
    inp = json.dumps({"input_data": [[float(v) for v in x]]})
    ezkl.gen_witness(inp, str(cdir / "model.compiled"), str(work / "w.json"), str(cdir / "vk.key"), str(cdir / "kzg.srs"))
    ezkl.prove(str(work / "w.json"), str(cdir / "model.compiled"), str(cdir / "pk.key"), str(work / "p.json"), str(cdir / "kzg.srs"))
    return json.loads((work / "p.json").read_text())


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("ver")
    cfg, circuits, layers_by = {}, {}, {}
    for seed, name in enumerate(["alpha", "beta"]):
        rng = np.random.default_rng(100 + seed)
        w, b, t = rng.normal(0, 0.6, D), rng.normal(0, 0.2), -0.1
        X = rng.normal(0, 1, (80, D)).astype(np.float32)
        layers = [(w.reshape(1, -1), np.array([b]))]
        claim, score = root / f"{name}.onnx", root / f"{name}_s.onnx"
        build_onnx(layers, t, False, claim); build_onnx(layers, t, True, score)
        cdir = root / "full" / "circuit" / name
        zk.compile_circuits(claim, score, X, t, cdir, root / "full" / "tests" / name, insecure=True,
                            pairs=[(6, 18)], n_hard=20, n_random=10)
        vdir = root / "vroot" / "circuit" / name  # verifier-only files
        vdir.mkdir(parents=True)
        for f in ["settings.json", "vk.key", "kzg.srs"]:
            shutil.copy(cdir / f, vdir / f)
        sess = ort.InferenceSession(str(claim))
        claims = np.array([int(sess.run(["claim"], {"input": r[None, :]})[0][0, 0]) for r in X])
        circuits[name] = {"cdir": cdir, "x_hold": X[int(np.argmax(claims == 1))], "x_fail": X[int(np.argmax(claims == 0))],
                          "layers": layers, "t": t}
        cfg[name] = {"name": name, "frozen": True, "circuit_dir": f"circuit/{name}",
                     "claim_text_holds": HOLDS[name], "claim_text_fails": FAILS[name]}
    work = root / "work"; work.mkdir()
    # altered-weights circuit for alpha: same settings, different weights
    a = circuits["alpha"]
    (w, b), t = a["layers"][0], a["t"]
    w2 = w.copy(); w2[0, 0] += 0.5
    alt_onnx = root / "alpha_alt.onnx"
    build_onnx([(w2, b)], t, False, alt_onnx)
    sc = json.loads((a["cdir"] / "settings.json").read_text())["run_args"]
    alt_dir = root / "full" / "tests" / "alpha" / "altered"
    zk.build_circuit(alt_onnx, alt_dir, "", (sc["input_scale"], sc["param_scale"]), sc["logrows"], alt_dir / "kzg.srs", True)
    shutil.copy(a["cdir"] / "kzg.srs", alt_dir / "kzg.srs")  # same SRS as the real circuit
    client = create_app(cfg, root / "vroot", allowed_origins=["http://localhost:5173"]).test_client()
    return {"client": client, "c": circuits, "work": work, "alt_dir": alt_dir, "cfg": cfg, "vroot": root / "vroot"}


def post(env, body, **kw):
    return env["client"].post("/verify", json=body, **kw)


def payload(env, domain, which="x_hold", proof=None):
    proof = proof or make_proof(env["c"][domain]["cdir"], env["c"][domain][which], env["work"])
    return {"domain": domain, "proof": proof, "public_output": proof["instances"]}


def test_valid_proof_claim_holds(env):
    r = post(env, payload(env, "alpha", "x_hold"))
    assert r.status_code == 200
    assert r.get_json() == {"valid": True, "claim_holds": True, "claim": HOLDS["alpha"]}


def test_valid_proof_claim_fails_is_not_a_pass(env):
    r = post(env, payload(env, "beta", "x_fail")).get_json()
    assert r == {"valid": True, "claim_holds": False, "claim": FAILS["beta"]}
    assert r["claim"] != HOLDS["beta"]


def test_tampered_proof_bytes_are_invalid(env):
    p = payload(env, "alpha")
    p["proof"]["proof"][10] ^= 1
    assert post(env, p).get_json() == {"valid": False, "claim_holds": None, "claim": None}


def test_tampered_public_instance_is_invalid(env):
    p = payload(env, "alpha", "x_hold")  # claim 1
    flipped = [["00" * 32]]
    p["proof"]["instances"], p["public_output"] = flipped, flipped  # attacker edits both consistently
    assert post(env, p).get_json()["valid"] is False


def test_public_output_must_match_the_proof(env):
    p = payload(env, "alpha", "x_fail")  # genuine proof of "claim fails"
    p["public_output"] = [["01" + "00" * 31]]  # client claims it holds
    r = post(env, p).get_json()
    assert r == {"valid": False, "claim_holds": None, "claim": None}


def test_proof_for_the_other_domain_is_invalid(env):
    p = payload(env, "alpha")
    p["domain"] = "beta"
    assert post(env, p).get_json()["valid"] is False


def test_proof_from_different_weights_fails_under_the_real_vk(env):
    proof = make_proof(env["alt_dir"], env["c"]["alpha"]["x_hold"], env["work"])
    r = post(env, {"domain": "alpha", "proof": proof, "public_output": proof["instances"]}).get_json()
    assert r["valid"] is False and r["claim"] is None


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(record={"x": 1}),            # a raw record must never be accepted
    lambda p: p.update(claim="holds"),              # no client-supplied claim
    lambda p: p.pop("public_output"),
    lambda p: p.pop("proof"),
    lambda p: p.update(domain="nope"),
    lambda p: p.update(domain=5),
    lambda p: p.update(proof="not an object"),
    lambda p: p.update(public_output="not a list"),
])
def test_malformed_requests_get_400(env, mutate):
    p = copy.deepcopy(payload(env, "alpha"))
    mutate(p)
    assert post(env, p).status_code == 400


def test_non_json_and_non_object_bodies(env):
    assert env["client"].post("/verify", data="nope").status_code == 400
    assert post(env, [1, 2]).status_code == 400


def test_garbage_proof_is_invalid_not_an_error(env):
    for proof in [{}, {"instances": "x"}, {"instances": [["zz"]]}, {"instances": [["02" + "00" * 31]], "proof": []}]:
        inst = proof.get("instances")
        r = post(env, {"domain": "alpha", "proof": proof, "public_output": inst if isinstance(inst, list) else []})
        assert r.status_code == 200 and r.get_json()["valid"] is False


def test_only_one_route_and_it_takes_no_records(env):
    rules = {(r.rule, tuple(sorted(r.methods - {"HEAD", "OPTIONS"}))) for r in env["client"].application.url_map.iter_rules()}
    assert rules == {("/verify", ("POST",)), ("/static/<path:filename>", ("GET",))}
    assert env["client"].get("/verify").status_code == 405


def test_verifier_runs_without_pk_or_model_files(env):
    names = {p.name for p in env["vroot"].rglob("*") if p.is_file()}
    assert names == {"settings.json", "vk.key", "kzg.srs"}  # the app in this fixture was built from exactly these
    src = "".join((ROOT / "server" / f).read_text() for f in ["verifier.py", "app.py"]) + (ROOT / "server/routes/verify.py").read_text()
    for quoted in ['"pk.key"', "'pk.key'", '"model.onnx"', "'model.onnx'", "onnx.load", "InferenceSession"]:
        assert quoted not in src  # the code never opens the proving key or the model (docstrings may mention them)


def test_cors_only_for_the_frontend_origin(env):
    ok = post(env, payload(env, "alpha"), headers={"Origin": "http://localhost:5173"})
    assert ok.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
    other = post(env, payload(env, "alpha"), headers={"Origin": "https://evil.example"})
    assert "Access-Control-Allow-Origin" not in other.headers
