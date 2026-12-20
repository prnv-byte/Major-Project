"""End-to-end check of circuit/compile.py on a SYNTHETIC model (no real data, insecure test SRS).

Confirms: scale search runs, both circuits build, a proof verifies, the claim is read from the proof's instance,
a tampered instance is rejected, and a proof from altered weights fails under the real vk.
"""
import importlib.util
import json
import sys
from pathlib import Path

import ezkl
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from export_onnx import build_onnx  # noqa: E402

spec = importlib.util.spec_from_file_location("zk_compile", ROOT / "circuit" / "compile.py")
zk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zk)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synth")
    rng = np.random.default_rng(0)
    stds = np.array([12.0, 2800.0, 1.1, 0.4]); means = np.array([21.0, 3200.0, 3.0, 1.2])
    n_num, n_oh = 4, 10
    w_std = rng.normal(0, 0.4, n_num + n_oh); t = -0.8
    w = w_std.copy(); w[:n_num] /= stds
    b = -0.9 - (w_std[:n_num] * means / stds).sum()
    X = np.hstack([means + stds * rng.normal(0, 1, (120, n_num)), (rng.random((120, n_oh)) < 0.2)]).astype(np.float32)
    X[:, 1] = np.abs(X[:, 1])
    layers = [(w.reshape(1, -1), np.array([b]))]
    claim, score = tmp / "model.onnx", tmp / "model_score.onnx"
    build_onnx(layers, t, False, claim); build_onnx(layers, t, True, score)
    cdir, tdir = tmp / "circuit", tmp / "tests_circuit"
    meta = zk.compile_circuits(claim, score, X, t, cdir, tdir, insecure=True,
                               pairs=[(5, 18), (6, 19)], n_hard=30, n_random=20)
    return {"meta": meta, "cdir": cdir, "tdir": tdir, "X": X, "tmp": tmp, "layers": layers, "t": t}


def test_compiles_and_smoke_proof(built):
    m = built["meta"]
    assert m["visibility"] == {"input": "private", "param": "fixed", "output": "public"}
    assert m["srs_source"] == "INSECURE_LOCAL_TEST_SRS"
    assert m["smoke_test"]["proof_bytes"] > 0
    for f in ["settings.json", "model.compiled", "pk.key", "vk.key", "kzg.srs", "circuit_meta.json"]:
        assert (built["cdir"] / f).exists(), f
    for f in ["score_settings.json", "score_model.compiled", "score_pk.key", "score_vk.key"]:
        assert (built["tdir"] / f).exists(), f
    s1 = json.loads((built["cdir"] / "settings.json").read_text())["run_args"]
    s2 = json.loads((built["tdir"] / "score_settings.json").read_text())["run_args"]
    assert (s1["input_scale"], s1["param_scale"], s1["logrows"]) == (s2["input_scale"], s2["param_scale"], s2["logrows"])


def test_tamper_and_pinning(built):
    cdir, tmp, X = built["cdir"], built["tmp"], built["X"]
    rec = X[3]
    (tmp / "in.json").write_text(json.dumps({"input_data": [[float(v) for v in rec]]}))
    srs = str(cdir / "kzg.srs")
    ezkl.gen_witness(str(tmp / "in.json"), str(cdir / "model.compiled"), str(tmp / "wit.json"), str(cdir / "vk.key"), srs)
    ezkl.prove(str(tmp / "wit.json"), str(cdir / "model.compiled"), str(cdir / "pk.key"), str(tmp / "proof.json"), srs)
    assert ezkl.verify(str(tmp / "proof.json"), str(cdir / "settings.json"), str(cdir / "vk.key"), srs)

    p = json.loads((tmp / "proof.json").read_text())
    flipped = "00" * 32 if zk.claim_from_proof(tmp / "proof.json") else "01" + "00" * 31
    p["instances"] = [[flipped]]
    (tmp / "tampered.json").write_text(json.dumps(p))
    with pytest.raises(Exception):
        ezkl.verify(str(tmp / "tampered.json"), str(cdir / "settings.json"), str(cdir / "vk.key"), srs)

    # same settings, different weights -> proof must not verify under the REAL vk (model pinning)
    (w, b), t = built["layers"][0], built["t"]
    w2 = w.copy(); w2[0, 0] += 0.01
    alt = tmp / "alt.onnx"
    build_onnx([(w2, b)], t, False, alt)
    alt_dir = tmp / "alt"; alt_dir.mkdir()
    sc = json.loads((cdir / "settings.json").read_text())["run_args"]
    zk.build_circuit(alt, alt_dir, "", (sc["input_scale"], sc["param_scale"]), sc["logrows"], alt_dir / "kzg.srs", True)
    ezkl.gen_witness(str(tmp / "in.json"), str(alt_dir / "model.compiled"), str(tmp / "wit_alt.json"), str(alt_dir / "vk.key"), str(alt_dir / "kzg.srs"))
    ezkl.prove(str(tmp / "wit_alt.json"), str(alt_dir / "model.compiled"), str(alt_dir / "pk.key"), str(tmp / "proof_alt.json"), str(alt_dir / "kzg.srs"))
    with pytest.raises(Exception):
        ezkl.verify(str(tmp / "proof_alt.json"), str(cdir / "settings.json"), str(cdir / "vk.key"), srs)


def test_compare_logic_on_synthetic_circuit(built):
    """circuit/compare_test_set.py: circuit outputs vs the float model on synthetic records, plus report text."""
    spec2 = importlib.util.spec_from_file_location("zk_compare", ROOT / "circuit" / "compare_test_set.py")
    cmp_ = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(cmp_)
    X, (w, b), t = built["X"][:40], built["layers"][0], built["t"]
    ref = X.astype(np.float64) @ w.reshape(-1) + b[0]
    ref_claim = (ref < t).astype(float)
    work = built["tmp"] / "cmp"; work.mkdir()
    so, fs = cmp_.circuit_outputs(built["tdir"] / "score_model.compiled", built["tdir"] / "score_settings.json", X, work)
    co, fc = cmp_.circuit_outputs(built["cdir"] / "model.compiled", built["cdir"] / "settings.json", X, work)
    res = cmp_.compare(ref, ref_claim, so, co, set(fs), set(fc), 0.05, t)
    assert not fs and not fc
    assert res["score_max_err"] < 0.05 and not res["score_outside_tol"]
    assert not res["claim_mismatches"] and not res["variant_vs_shipped_disagree"]
    # a deliberately wrong reference claim must be reported as a mismatch (the comparison cannot pass vacuously)
    bad = ref_claim.copy(); bad[0] = 1 - bad[0]
    assert cmp_.compare(ref, bad, so, co, set(), set(), 0.05, t)["claim_mismatches"] == [0]
