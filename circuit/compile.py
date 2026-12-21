"""Phase 2, step 2: choose quantisation scales, compile both circuits, generate keys.

Run from the project root (needs network for the real SRS download):
    python circuit/compile.py --domain financial
    python circuit/compile.py --domain medical
Options:
    --scales 6,19         skip the scale search and use this (input_scale, param_scale) pair
    --insecure-test-srs   use a locally generated SRS (NOT secure; for offline testing only, recorded in the metadata)

Outputs
    circuit/<domain>/   settings.json, model.compiled, pk.key, vk.key, kzg.srs, circuit_meta.json   (shipped: claim only)
    tests/circuits/<domain>/   score_settings.json, score_model.compiled, score_pk.key, score_vk.key, kzg.srs   (test-only: score + claim)

Scales are chosen on TRAIN + VALIDATION records only, never on the test split. Inputs are private,
parameters fixed (weights baked into vk.key), output public. Both variants share the same scales and logrows.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import sys
import time
from pathlib import Path

import ezkl
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

# (input_scale, param_scale). input + param stays <= 25 so the Less comparison does not overflow its decomposition range.
CANDIDATE_SCALES = [(4, 16), (4, 18), (4, 20), (5, 16), (5, 18), (5, 20), (6, 16), (6, 18), (6, 19),
                    (7, 16), (7, 18), (8, 16), (8, 17), (9, 16), (10, 15)]


def run_args(scales: tuple, logrows: int | None = None) -> "ezkl.PyRunArgs":
    a = ezkl.PyRunArgs()
    a.input_visibility, a.param_visibility, a.output_visibility = "private", "fixed", "public"
    a.input_scale, a.param_scale = scales
    if logrows:
        a.logrows = logrows
    return a


def read_settings(path) -> dict:
    return json.loads(Path(path).read_text())


def run_witness(compiled, out_scales: list, record: np.ndarray, work: Path) -> list:
    """Quantised forward pass of the circuit for one record; returns decoded outputs as floats."""
    inp = work / "w_in.json"
    inp.write_text(json.dumps({"input_data": [[float(v) for v in record]]}))
    wit = ezkl.gen_witness(str(inp), str(compiled), str(work / "w_out.json"))
    return [float(ezkl.felt_to_float(o[0], s)) for o, s in zip(wit["outputs"], out_scales)]


def evaluate_scales(score_onnx, X: np.ndarray, threshold_logit: float, work: Path, pairs=None,
                    n_hard: int = 300, n_random: int = 200, seed: int = 42) -> list:
    """For each scale pair: witness failures, claim flips and max score error on hard (near-threshold) + random records."""
    pairs = pairs or CANDIDATE_SCALES
    sess = ort.InferenceSession(str(score_onnx))
    ref = np.array([sess.run(["score", "claim"], {"input": r[None, :].astype(np.float32)}) for r in X], dtype=object)
    ref_score = np.array([float(o[0][0, 0]) for o in ref])
    ref_claim = np.array([float(o[1][0, 0]) for o in ref])
    order = np.argsort(np.abs(ref_score - threshold_logit))
    rng = np.random.default_rng(seed)
    rest = order[n_hard:]
    idx = np.unique(np.concatenate([order[:n_hard], rng.choice(rest, size=min(n_random, len(rest)), replace=False)]))
    table = []
    for pair in pairs:
        work.mkdir(parents=True, exist_ok=True)
        set_path, comp = work / "sel_settings.json", work / "sel.compiled"
        ezkl.gen_settings(str(score_onnx), str(set_path), py_run_args=run_args(pair))
        ezkl.compile_circuit(str(score_onnx), str(comp), str(set_path))
        out_scales = read_settings(set_path)["model_output_scales"]
        fails = flips = 0
        max_err = 0.0
        for i in idx:
            try:
                s, c = run_witness(comp, out_scales, X[i], work)
            except Exception:
                fails += 1
                continue
            flips += int(c != ref_claim[i])
            max_err = max(max_err, abs(s - ref_score[i]))
        table.append({"input_scale": pair[0], "param_scale": pair[1], "records": int(len(idx)),
                      "witness_failures": fails, "claim_flips": flips, "max_abs_score_error": max_err})
        print(f"  scales {pair}: failures {fails}, claim flips {flips}, max score error {max_err:.2e}", flush=True)
    return table


def best_valid(table: list):
    """Row with zero failures and zero flips and the smallest score error (ties: smaller scale sum), or None."""
    ok = [r for r in table if r["witness_failures"] == 0 and r["claim_flips"] == 0]
    return min(ok, key=lambda r: (r["max_abs_score_error"], r["input_scale"] + r["param_scale"])) if ok else None


def select_scales(score_onnx, X: np.ndarray, threshold_logit: float, work: Path, pairs=None,
                  n_hard: int = 300, n_random: int = 200, seed: int = 42) -> tuple:
    """Pick the scale pair with no witness failures and no claim flips on hard + random records."""
    table = evaluate_scales(score_onnx, X, threshold_logit, work, pairs, n_hard, n_random, seed)
    best = best_valid(table)
    if best is None:
        raise RuntimeError("No candidate scale pair gives zero failures and zero claim flips. "
                           "Widen CANDIDATE_SCALES or fall back to option B (standardisation outside the circuit).")
    return (best["input_scale"], best["param_scale"]), table


def choose_logrows(onnx_paths: list, scales: tuple, work: Path) -> int:
    """Smallest comfortable logrows: 2^L at least 8x the rows the circuit needs (never below 8, never above 17)."""
    need = 0
    for p in onnx_paths:
        s = work / "lr_settings.json"
        ezkl.gen_settings(str(p), str(s), py_run_args=run_args(scales))
        need = max(need, read_settings(s)["num_rows"])
    return int(min(17, max(8, math.ceil(math.log2(need)) + 3)))


def fetch_srs(settings_path, srs_path, insecure: bool) -> str:
    """Real SRS download (async in ezkl 23), or an insecure local SRS for offline tests."""
    if insecure:
        ezkl.gen_srs(str(srs_path), read_settings(settings_path)["run_args"]["logrows"])
        return "INSECURE_LOCAL_TEST_SRS"

    async def go():
        return await ezkl.get_srs(settings_path=str(settings_path), srs_path=str(srs_path))
    asyncio.run(go())
    return "ezkl_public_srs"


def build_circuit(onnx_path, out_dir: Path, prefix: str, scales: tuple, logrows: int, srs_path: Path, insecure: bool) -> str:
    """gen_settings -> compile -> SRS -> setup. Returns the SRS source label."""
    out_dir.mkdir(parents=True, exist_ok=True)
    settings, comp = out_dir / f"{prefix}settings.json", out_dir / f"{prefix}model.compiled"
    ezkl.gen_settings(str(onnx_path), str(settings), py_run_args=run_args(scales, logrows))
    ezkl.compile_circuit(str(onnx_path), str(comp), str(settings))
    src = "reused"
    if not srs_path.exists():
        src = fetch_srs(settings, srs_path, insecure)
    ezkl.setup(str(comp), str(out_dir / f"{prefix}vk.key"), str(out_dir / f"{prefix}pk.key"), str(srs_path))
    return src


def claim_from_proof(proof_path) -> int:
    """The claim bit is the single public instance (32-byte little-endian hex)."""
    inst = json.loads(Path(proof_path).read_text())["instances"][0][0]
    return int.from_bytes(bytes.fromhex(inst), "little")


def smoke_prove(out_dir: Path, record: np.ndarray, expected_claim: int, work: Path) -> dict:
    """Prove and verify one record on the shipped circuit and check the proof's claim. Informal timing only."""
    comp, srs = out_dir / "model.compiled", out_dir / "kzg.srs"
    out_scales = read_settings(out_dir / "settings.json")["model_output_scales"]
    inp = work / "s_in.json"
    inp.write_text(json.dumps({"input_data": [[float(v) for v in record]]}))
    ezkl.gen_witness(str(inp), str(comp), str(work / "s_wit.json"), str(out_dir / "vk.key"), str(srs))
    t0 = time.perf_counter()
    ezkl.prove(str(work / "s_wit.json"), str(comp), str(out_dir / "pk.key"), str(work / "s_proof.json"), str(srs))
    t1 = time.perf_counter()
    ok = ezkl.verify(str(work / "s_proof.json"), str(out_dir / "settings.json"), str(out_dir / "vk.key"), str(srs))
    t2 = time.perf_counter()
    claim = claim_from_proof(work / "s_proof.json")
    if not ok or claim != expected_claim:
        raise RuntimeError(f"Smoke proof failed: verify={ok}, proof claim={claim}, expected {expected_claim}")
    return {"prove_seconds": round(t1 - t0, 2), "verify_seconds": round(t2 - t1, 3),
            "proof_bytes": (work / "s_proof.json").stat().st_size}


def compile_circuits(claim_onnx, score_onnx, X: np.ndarray, threshold_logit: float, circuit_dir: Path,
                     test_dir: Path, scales=None, insecure: bool = False, pairs=None, n_hard=300, n_random=200) -> dict:
    work = test_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    table = None
    if scales is None:
        print("Searching quantisation scales on train + validation records...")
        scales, table = select_scales(score_onnx, X, threshold_logit, work, pairs, n_hard, n_random)
    print(f"Using scales (input, param) = {scales}")
    logrows = choose_logrows([claim_onnx, score_onnx], scales, work)
    print(f"logrows = {logrows}")
    srs = circuit_dir / "kzg.srs"
    src = build_circuit(claim_onnx, circuit_dir, "", scales, logrows, srs, insecure)
    test_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(srs, test_dir / "kzg.srs")
    build_circuit(score_onnx, test_dir, "score_", scales, logrows, test_dir / "kzg.srs", insecure)

    sess = ort.InferenceSession(str(claim_onnx))
    rec = X[0]
    expected = int(sess.run(["claim"], {"input": rec[None, :].astype(np.float32)})[0][0, 0])
    smoke = smoke_prove(circuit_dir, rec, expected, work)
    meta = {"ezkl_version": ezkl.__version__ if hasattr(ezkl, "__version__") else "23.0.5",
            "input_scale": scales[0], "param_scale": scales[1], "logrows": logrows,
            "visibility": {"input": "private", "param": "fixed", "output": "public"},
            "srs_source": src, "threshold_logit": threshold_logit, "scale_search": table, "smoke_test": smoke}
    (circuit_dir / "circuit_meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    return meta


def run(domain: str, scales, insecure: bool) -> None:
    from circuit_io import raw_circuit_inputs
    from data_prep import Preprocessor, load_domain, make_splits
    ckpt = ROOT / "model" / "checkpoints" / domain
    frozen = json.loads((ckpt / "frozen.json").read_text())
    prep = Preprocessor.from_dict(json.loads((ckpt / "preprocessor.json").read_text()))
    Xdf, y = load_domain(domain)
    sp = make_splits(y)
    fit_idx = np.sort(np.concatenate([sp["train"], sp["val"]]))  # never the test split
    X = raw_circuit_inputs(prep, Xdf[prep.numeric + prep.categorical].iloc[fit_idx])
    meta = compile_circuits(ROOT / "circuit" / domain / "model.onnx", ROOT / "tests" / "circuits" / domain / "model_score.onnx",
                            X, frozen["threshold_logit"], ROOT / "circuit" / domain, ROOT / "tests" / "circuits" / domain,
                            scales=scales, insecure=insecure)
    print(json.dumps({k: v for k, v in meta.items() if k != "scale_search"}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["financial", "medical"], required=True)
    ap.add_argument("--scales", help="input_scale,param_scale, e.g. 6,19")
    ap.add_argument("--insecure-test-srs", action="store_true")
    a = ap.parse_args()
    run(a.domain, tuple(int(v) for v in a.scales.split(",")) if a.scales else None, a.insecure_test_srs)
