"""Phase 6: benchmark proof generation, verification and proof size across model size, quantisation precision and domain.

Run from the project root (needs network for the real SRS downloads; first run of a new logrows downloads its SRS):
    python benchmarks/run_benchmarks.py --quick          # small smoke run first (a few minutes)
    python benchmarks/run_benchmarks.py                  # full run (tens of minutes)

Axes
  model_size : logistic regression (the frozen model, unchanged) and small networks trained on train + validation with the
               Phase 1 recipe. These networks are BENCHMARK-ONLY: not selected, not evaluated for accuracy, never shipped.
  precision  : the frozen logistic regression over a grid of (input_scale, param_scale).
Every number in the results comes from this script's measurements. Failures are recorded as failures, never filled in.
Variant files (onnx, settings, keys, SRS) go to benchmarks/circuits/<domain>/<variant>/ and NEVER into circuit/<domain>/.

Timing notes: prove and verify are timed around the ezkl call, so they include loading the key and SRS from disk, as the
local service and the verifier do. The first prove per variant is reported separately (cold caches). Timings depend on the
machine; the environment is recorded in the results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import ezkl
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("model", "circuit", "benchmarks"):
    sys.path.insert(0, str(ROOT / sub))
import compile as zkc  # noqa: E402  (circuit/compile.py)
from export_onnx import build_onnx, fold_standardisation  # noqa: E402

ARCHS = {"logreg": [], "nn_8": [8], "nn_16": [16], "nn_32": [32], "nn_64": [64], "nn_8_4": [8, 4], "nn_32_16": [32, 16]}
QUICK_ARCHS = ["logreg", "nn_8", "nn_16"]
GRID_INPUT, GRID_PARAM = [3, 4, 6, 8, 10], [8, 12, 16, 20]
QUICK_INPUT, QUICK_PARAM = [4, 8], [12, 20]
FALLBACK_PAIRS = zkc.CANDIDATE_SCALES + [(7, 7), (8, 8), (9, 9), (10, 10), (12, 12)]
N_HARD, N_RANDOM = 60, 40  # records used to check each variant's quantisation (train + validation only)


# ---------- helpers ----------
def guard_output_dir(path: Path) -> Path:
    """Benchmark artefacts may never be written into the shipped circuit directories or the test circuits."""
    p = path.resolve()
    for forbidden in (ROOT / "circuit", ROOT / "tests"):
        if forbidden.resolve() in (p, *p.parents):
            raise ValueError(f"refusing to write benchmark files under {forbidden}")
    return path


def environment() -> dict:
    def cpu():
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
        return platform.processor() or "unknown"

    def mem_gb():
        try:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except (ValueError, OSError):
            return None

    def ver(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        commit = None
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "platform": platform.platform(),
            "cpu": cpu(), "cpu_count": os.cpu_count(), "memory_gb": mem_gb(), "python": platform.python_version(),
            "ezkl": ver("ezkl"), "onnxruntime": ver("onnxruntime"), "onnx": ver("onnx"), "numpy": ver("numpy"),
            "torch": ver("torch"), "git_commit": commit}


def stats(xs: list) -> dict:
    xs = sorted(xs)
    q = statistics.quantiles(xs, n=4) if len(xs) >= 2 else [xs[0], xs[0], xs[0]]
    return {"n": len(xs), "median": statistics.median(xs), "min": xs[0], "max": xs[-1], "mean": statistics.fmean(xs),
            "stdev": statistics.stdev(xs) if len(xs) > 1 else 0.0, "p25": q[0], "p75": q[2]}


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def n_params(layers: list) -> int:
    return int(sum(w.size + b.size for w, b in layers))


def ensure_srs(variant_dir: Path, logrows: int, cache: Path, settings: Path, insecure: bool) -> str:
    """Give the variant a kzg.srs: copy from the cache if present, otherwise fetch (or generate when insecure) and cache it."""
    cache.mkdir(parents=True, exist_ok=True)
    tag = "insecure" if insecure else "public"
    cached, target = cache / f"kzg{logrows}_{tag}.srs", variant_dir / "kzg.srs"
    if cached.exists():
        shutil.copy(cached, target)
        return "cached:" + ("INSECURE_LOCAL_TEST_SRS" if insecure else "ezkl_public_srs")
    label = zkc.fetch_srs(settings, target, insecure)
    shutil.copy(target, cached)
    return label


# ---------- one circuit ----------
def benchmark_circuit(claim_onnx: Path, variant_dir: Path, scales: tuple, record: np.ndarray, repeats: int,
                      cache: Path, insecure: bool) -> dict:
    """Compile, set up, then time witness, prove (first + repeats) and verify. Raises on any failure."""
    guard_output_dir(variant_dir)
    work = variant_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    logrows = zkc.choose_logrows([claim_onnx], scales, work)
    settings, compiled = variant_dir / "settings.json", variant_dir / "model.compiled"
    ezkl.gen_settings(str(claim_onnx), str(settings), py_run_args=zkc.run_args(scales, logrows))
    ezkl.compile_circuit(str(claim_onnx), str(compiled), str(settings))
    num_rows = zkc.read_settings(settings).get("num_rows")
    srs_label = ensure_srs(variant_dir, logrows, cache, settings, insecure)
    srs, pk, vk = variant_dir / "kzg.srs", variant_dir / "pk.key", variant_dir / "vk.key"
    setup_s, _ = timed(lambda: ezkl.setup(str(compiled), str(vk), str(pk), str(srs)))

    payload = json.dumps({"input_data": [[float(v) for v in record]]})
    wit, proof = variant_dir / "witness.json", variant_dir / "proof.json"
    witness_s = [timed(lambda: ezkl.gen_witness(payload, str(compiled), str(wit), str(vk), str(srs)))[0] for _ in range(repeats)]
    prove = lambda: ezkl.prove(str(wit), str(compiled), str(pk), str(proof), str(srs))  # noqa: E731
    first_prove_s, _ = timed(prove)  # cold caches: reported separately, not in the statistics
    prove_s = [timed(prove)[0] for _ in range(repeats)]
    verify = lambda: ezkl.verify(str(proof), str(settings), str(vk), str(srs))  # noqa: E731
    verify_s = []
    for _ in range(max(repeats, 5)):
        dt, ok = timed(verify)
        if not ok:
            raise RuntimeError("verification returned False")
        verify_s.append(dt)
    p = json.loads(proof.read_text())
    shutil.rmtree(work, ignore_errors=True)
    return {"logrows": logrows, "num_rows": num_rows, "srs_source": srs_label, "setup_s": setup_s,
            "first_prove_s": first_prove_s, "raw": {"witness_s": witness_s, "prove_s": prove_s, "verify_s": verify_s},
            "proof_json_bytes": size(proof), "proof_bytes": len(p["proof"]) if isinstance(p.get("proof"), list) else None,
            "pk_bytes": size(pk), "vk_bytes": size(vk), "srs_bytes": size(srs), "compiled_bytes": size(compiled)}


def flatten(row: dict) -> dict:
    """Row for the CSV: statistics of the raw repeats, no lists."""
    out = {k: v for k, v in row.items() if k != "raw"}
    for name, xs in (row.get("raw") or {}).items():
        s = stats(xs)
        for k in ("median", "min", "max", "p25", "p75"):
            out[f"{name[:-2]}_{k}_s"] = s[k]
    return out


# ---------- variants ----------
def pick_scales(score_onnx: Path, X: np.ndarray, t: float, work: Path, preferred: tuple) -> tuple:
    """Use the shipped pair if it is clean for this model; otherwise search. Returns (pair or None, source, table)."""
    table = zkc.evaluate_scales(score_onnx, X, t, work, [preferred], N_HARD, N_RANDOM)
    if zkc.best_valid(table):
        return preferred, "shipped_pair", table
    table += zkc.evaluate_scales(score_onnx, X, t, work, [p for p in FALLBACK_PAIRS if p != preferred], N_HARD, N_RANDOM)
    best = zkc.best_valid(table)
    return ((best["input_scale"], best["param_scale"]) if best else None), "searched", table


def base_row(domain, axis, variant, hidden, layers, scales=None) -> dict:
    return {"domain": domain, "axis": axis, "variant": variant, "hidden_layers": "-".join(map(str, hidden)) or "none",
            "n_params": n_params(layers), "input_scale": scales[0] if scales else None,
            "param_scale": scales[1] if scales else None}


def run_domain(domain: str, data: dict, trainer, axes: list, archs: list, grid: tuple, repeats: int, out_root: Path,
               cache: Path, insecure: bool, prune: bool, emit) -> None:
    """data: prep, layers_std (frozen), X_raw, X_std, y_fit, t, shipped_scales. trainer(X_std, y, hidden) -> [(W, b)]."""
    record = data["X_raw"][0]
    t = data["t"]
    prep = data["prep"]

    def make_layers(arch):
        std = data["layers_std"] if arch == "logreg" else trainer(data["X_std"], data["y_fit"], ARCHS[arch])
        w0, b0 = fold_standardisation(std[0][0], std[0][1], prep)
        return [(w0, b0)] + list(std[1:])

    def run_one(axis, variant, hidden, layers, scales, source, table_row=None):
        vdir = guard_output_dir(out_root / domain / variant)
        shutil.rmtree(vdir, ignore_errors=True)
        vdir.mkdir(parents=True)
        claim, score = vdir / "model.onnx", vdir / "model_score.onnx"
        build_onnx(layers, t, False, claim)
        build_onnx(layers, t, True, score)
        row = base_row(domain, axis, variant, hidden, layers, scales)
        row["scale_source"] = source
        if scales is None:
            row.update(status="failed:no_valid_scales")
        else:
            if table_row:
                row.update({k: table_row[k] for k in ("witness_failures", "claim_flips", "max_abs_score_error", "records")})
            if row.get("witness_failures", 0) and axis == "precision":
                row.update(status="failed:witness")
            else:
                try:
                    row.update(benchmark_circuit(claim, vdir, scales, record, repeats, cache, insecure))
                    row["status"] = "ok"
                except Exception as exc:  # recorded, never hidden; message omitted (may be long or contain data)
                    row["status"] = f"failed:{type(exc).__name__}"
        if prune:
            for f in ("pk.key", "kzg.srs"):
                (vdir / f).unlink(missing_ok=True)
        emit(row)
        print(f"[{domain}] {axis}/{variant}: {row['status']}"
              + (f", prove median {stats(row['raw']['prove_s'])['median']:.2f}s" if row.get("raw") else ""), flush=True)

    if "model_size" in axes:
        for arch in archs:
            hidden, layers = ARCHS[arch], make_layers(arch)
            work = out_root / domain / f"_work_{arch}"
            work.mkdir(parents=True, exist_ok=True)
            score = work / "score.onnx"
            build_onnx(layers, t, True, score)
            scales, source, table = pick_scales(score, data["X_raw"], t, work, data["shipped_scales"])
            shutil.rmtree(work, ignore_errors=True)
            chosen = next((r for r in table if scales and (r["input_scale"], r["param_scale"]) == scales), None)
            run_one("model_size", arch, hidden, layers, scales, source, chosen)
    if "precision" in axes:
        layers = make_layers("logreg")
        work = out_root / domain / "_work_precision"
        work.mkdir(parents=True, exist_ok=True)
        score = work / "score.onnx"
        build_onnx(layers, t, True, score)
        for i in grid[0]:
            for p in grid[1]:
                (row,) = zkc.evaluate_scales(score, data["X_raw"], t, work, [(i, p)], N_HARD, N_RANDOM)
                run_one("precision", f"logreg_i{i}_p{p}", [], layers, (i, p), "grid", row)
        shutil.rmtree(work, ignore_errors=True)


# ---------- real data ----------
def load_domain_data(domain: str) -> dict:
    from circuit_io import raw_circuit_inputs
    from data_prep import load_domain, make_splits
    from export_onnx import load_frozen
    layers_std, prep, frozen, _ = load_frozen(domain)
    meta = json.loads((ROOT / "circuit" / domain / "circuit_meta.json").read_text())  # read only
    Xdf, y = load_domain(domain)
    sp = make_splits(y)
    fit = np.sort(np.concatenate([sp["train"], sp["val"]]))  # never the test split
    Xf = Xdf[prep.numeric + prep.categorical].iloc[fit]
    return {"prep": prep, "layers_std": layers_std, "X_raw": raw_circuit_inputs(prep, Xf), "X_std": prep.transform(Xf),
            "y_fit": y[fit], "t": frozen["threshold_logit"], "shipped_scales": (meta["input_scale"], meta["param_scale"])}


def torch_trainer(X_std, y, hidden):
    """Phase 1 recipe (full-batch Adam, 300 epochs). Benchmark-only networks; no accuracy is reported for them."""
    from train import fit_model
    model = fit_model(X_std, y, hidden)
    import torch.nn as nn
    return [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64))
            for m in model if isinstance(m, nn.Linear)]


# ---------- output ----------
def write_results(out_dir: Path, rows: list, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_results.json").write_text(json.dumps({"metadata": meta, "rows": rows}, indent=2))
    flat = [flatten(r) for r in rows]
    cols = list(dict.fromkeys(k for r in flat for k in r))
    with open(out_dir / "benchmark_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(flat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["financial", "medical", "both"], default="both")
    ap.add_argument("--axis", choices=["model_size", "precision", "both"], default="both")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="fewer variants and repeats, for a first smoke run")
    ap.add_argument("--insecure-test-srs", action="store_true", help="offline testing only; recorded in the results")
    ap.add_argument("--prune", action="store_true", help="delete pk.key and the SRS copy after each variant to save disk")
    ap.add_argument("--out-dir", default=str(ROOT / "benchmarks" / "results"))
    a = ap.parse_args()
    out_dir, circuits = Path(a.out_dir), ROOT / "benchmarks" / "circuits"
    repeats = 3 if a.quick and a.repeats == 5 else a.repeats
    archs = QUICK_ARCHS if a.quick else list(ARCHS)
    grid = (QUICK_INPUT, QUICK_PARAM) if a.quick else (GRID_INPUT, GRID_PARAM)
    axes = ["model_size", "precision"] if a.axis == "both" else [a.axis]
    domains = ["financial", "medical"] if a.domain == "both" else [a.domain]
    meta = {"environment": environment(), "args": vars(a), "repeats": repeats, "seed": 42,
            "records_per_scale_check": N_HARD + N_RANDOM, "timing_record": "first train+validation row of each domain",
            "note": "model_size networks are benchmark-only (not selected, no accuracy reported); times include key/SRS loading"}
    rows: list = []

    def emit(row):
        rows.append(row)
        write_results(out_dir, rows, meta)  # rewritten after every variant so a crash keeps partial results

    for d in domains:
        run_domain(d, load_domain_data(d), torch_trainer, axes, archs, grid, repeats, circuits, circuits / "_srs_cache",
                   a.insecure_test_srs, a.prune, emit)
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_results(out_dir, rows, meta)
    try:
        import make_charts
        make_charts.make_all(out_dir)
    except Exception as exc:
        print(f"charts skipped ({type(exc).__name__}); run: python benchmarks/make_charts.py")
    print(f"Results: {out_dir}")


if __name__ == "__main__":
    main()
