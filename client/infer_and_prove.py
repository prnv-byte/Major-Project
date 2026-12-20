"""Phase 3: local inference + zero-knowledge proof for ONE raw record. Runs on the user's own device only.

CLI (from the project root):
    python client/infer_and_prove.py --domain financial --record client/sample_records/financial/low_risk.json --out proof.json

Privacy rules enforced here (see Rules.md):
  * the record is turned into the circuit input in memory and passed to EZKL as an inline JSON string, so no input file is written;
  * `prove()` needs a witness FILE, and the witness contains the private inputs, so it lives in a RAM-backed private temp
    directory (/dev/shm on Linux, override with ZK_TMPDIR) that is deleted in a `finally` block;
  * EZKL error messages can echo private inputs, so they are NEVER logged or returned: only the exception class name is logged;
  * nothing about the record (values, dumps) is logged.
Result: { domain, proof, public_output }; public_output is the proof's own public instances (the claim bit).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import ezkl
import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from circuit_io import raw_circuit_inputs  # noqa: E402
from data_prep import Preprocessor  # noqa: E402

log = logging.getLogger("zkml.client")


class RecordError(ValueError):
    """The submitted record is invalid (HTTP 400). Messages name features, never submitted values."""


class ProverError(RuntimeError):
    """Server-side failure while proving (HTTP 500). The message is deliberately generic."""


@dataclass
class DomainAssets:
    name: str
    cfg: dict
    prep: Preprocessor
    circuit_dir: Path
    session: ort.InferenceSession  # float claim model, used only as a local sanity check


def load_assets(domain: str, cfg: dict, root: Path = ROOT) -> DomainAssets:
    """Load everything one domain needs on the device. Fails early with a clear message if a file is missing."""
    cdir = root / cfg["circuit_dir"]
    for f in ["model.compiled", "settings.json", "pk.key", "vk.key", "kzg.srs", "model.onnx"]:
        if not (cdir / f).exists():
            raise FileNotFoundError(f"{domain}: missing {cdir / f}. Run circuit/compile.py --domain {domain}")
    prep = Preprocessor.from_dict(json.loads((root / cfg["model"]["preprocessor"]).read_text()))
    return DomainAssets(domain, cfg, prep, cdir, ort.InferenceSession(str(cdir / "model.onnx")))


def validate_record(cfg: dict, record) -> dict:
    """Strict validation against the domain's feature schema. Raises RecordError (never echoes values)."""
    if not isinstance(record, dict):
        raise RecordError("record must be an object")
    schema = {f["name"]: f for f in cfg["features"]}
    unknown = sorted(set(record) - set(schema))
    if unknown:
        raise RecordError("unknown fields: " + ", ".join(str(k) for k in unknown))
    clean = {}
    for name, f in schema.items():
        if name not in record:
            raise RecordError(f"missing field: {name}")
        v = record[name]
        if v is None:
            if not f.get("nullable"):
                raise RecordError(f"{name} is required")
            clean[name] = None
        elif f["type"] == "number":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise RecordError(f"{name} must be a finite number")
            if not f["min"] <= v <= f["max"]:
                raise RecordError(f"{name} must be between {f['min']} and {f['max']}")
            clean[name] = float(v)
        else:
            if v not in {o["value"] for o in f["options"]}:
                raise RecordError(f"{name} is not a valid option")
            clean[name] = v
    return clean


def record_to_input(assets: DomainAssets, clean: dict) -> np.ndarray:
    """Imputation + one-hot happen here, OUTSIDE the proof. Numeric values stay in raw units (option A)."""
    prep = assets.prep
    row = {c: (np.nan if clean[c] is None else clean[c]) for c in prep.numeric}
    row.update({c: clean[c] for c in prep.categorical})
    df = pd.DataFrame([row], columns=prep.numeric + prep.categorical)
    df[prep.numeric] = df[prep.numeric].astype(float)
    return raw_circuit_inputs(prep, df)[0]


@contextlib.contextmanager
def private_workdir(tmp_root=None):
    """RAM-backed (where available) 0700 temp directory, always removed afterwards."""
    base = tmp_root or os.environ.get("ZK_TMPDIR") or ("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir())
    d = Path(tempfile.mkdtemp(prefix="zkml-", dir=str(base)))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def claim_from_instances(instances) -> int:
    return int.from_bytes(bytes.fromhex(instances[0][0]), "little")


def prove_record(assets: DomainAssets, record, tmp_root=None) -> tuple:
    """Validate -> circuit input -> witness -> proof -> local self-check. Returns (payload, info)."""
    clean = validate_record(assets.cfg, record)
    x = record_to_input(assets, clean)
    cdir = assets.circuit_dir
    payload_in = json.dumps({"input_data": [[float(v) for v in x]]})
    float_claim = int(assets.session.run(["claim"], {"input": x[None, :].astype(np.float32)})[0][0, 0])
    t0 = time.perf_counter()
    try:
        with private_workdir(tmp_root) as work:
            wit_path = work / "witness.json"
            ezkl.gen_witness(payload_in, str(cdir / "model.compiled"), str(wit_path),
                             str(cdir / "vk.key"), str(cdir / "kzg.srs"))
            proof_path = work / "proof.json"
            ezkl.prove(str(wit_path), str(cdir / "model.compiled"), str(cdir / "pk.key"), str(proof_path), str(cdir / "kzg.srs"))
            proof = json.loads(proof_path.read_text())  # full proof-file format; the dict prove() returns is not verifiable
            ok = ezkl.verify(str(proof_path), str(cdir / "settings.json"), str(cdir / "vk.key"), str(cdir / "kzg.srs"))
    except Exception as exc:  # never log str(exc): EZKL messages can contain private inputs
        log.error("proof generation failed (%s)", type(exc).__name__)
        raise ProverError("proof generation failed") from None
    if not ok:
        log.error("local proof self-check failed")
        raise ProverError("proof generation failed")
    claim = claim_from_instances(proof["instances"])
    if claim != float_claim:
        log.warning("quantisation flip: circuit claim differs from the float model's claim for one request")
    info = {"claim": claim, "float_claim": float_claim, "flipped": claim != float_claim,
            "seconds": round(time.perf_counter() - t0, 2)}
    return {"domain": assets.name, "proof": proof, "public_output": proof["instances"]}, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--record", required=True, help="JSON file with the raw record (stays on this device)")
    ap.add_argument("--out", help="write { domain, proof, public_output } here (contains no raw data)")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "config" / "domains.json").read_text())[a.domain]
    assets = load_assets(a.domain, cfg)
    try:
        payload, info = prove_record(assets, json.loads(Path(a.record).read_text()))
    except RecordError as e:
        sys.exit(f"Invalid record: {e}")
    text = cfg["claim_text_holds"] if info["claim"] else cfg["claim_text_fails"]
    print(f"Proof generated in {info['seconds']} s. Local claim: {text}.")
    if info["flipped"]:
        print("Note: the circuit's claim differs from the float model's claim (quantisation near the threshold).")
    print(cfg["disclaimer"])
    if a.out:
        Path(a.out).write_text(json.dumps(payload))
        print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
