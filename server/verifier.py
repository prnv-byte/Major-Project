"""Wraps EZKL verification for the verifier API.

Per domain it needs ONLY vk.key, settings.json and the SRS (kzg.srs) from the domain's circuit directory; it never
loads pk.key or the model. The claim is DERIVED from the public instance inside the verified proof and the domain
config's claim texts; nothing the client says about the claim is ever echoed.
"""
from __future__ import annotations

import json
import logging
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import ezkl

log = logging.getLogger("zkml.verifier")
INVALID = {"valid": False, "claim_holds": None, "claim": None}


@dataclass(frozen=True)
class DomainFiles:
    cfg: dict
    settings: Path
    vk: Path
    srs: Path


def claim_bit(proof) -> int | None:
    """The single public instance as 0 or 1, or None if the proof's instances are not exactly one valid claim bit."""
    inst = proof.get("instances") if isinstance(proof, dict) else None
    if not (isinstance(inst, list) and len(inst) == 1 and isinstance(inst[0], list) and len(inst[0]) == 1):
        return None
    h = inst[0][0]
    if not (isinstance(h, str) and len(h) == 64):
        return None
    try:
        value = int.from_bytes(bytes.fromhex(h), "little")
    except ValueError:
        return None
    return value if value in (0, 1) else None


class Verifier:
    def __init__(self, all_cfg: dict, root: Path):
        self.domains: dict[str, DomainFiles] = {}
        for name, cfg in all_cfg.items():
            if not cfg.get("frozen"):
                continue
            d = root / cfg["circuit_dir"]
            files = DomainFiles(cfg, d / "settings.json", d / "vk.key", d / "kzg.srs")
            for f in (files.settings, files.vk, files.srs):
                if not f.exists():
                    raise FileNotFoundError(f"{name}: missing {f}")
            self.domains[name] = files
        if not self.domains:
            raise RuntimeError("No frozen domains found.")
        self._lock = threading.Lock()

    def verify(self, domain: str, proof: dict, public_output: list) -> dict:
        """Return { valid, claim_holds, claim }. Any failure, including a malformed proof, is simply valid=false."""
        files = self.domains[domain]
        bit = claim_bit(proof)
        if bit is None or public_output != proof.get("instances"):
            return dict(INVALID)  # no valid claim bit, or the client's public_output does not match the proof itself
        with self._lock, tempfile.TemporaryDirectory(prefix="zkml-verify-") as tmp:
            path = Path(tmp) / "proof.json"
            path.write_text(json.dumps(proof))
            try:
                ok = bool(ezkl.verify(str(path), str(files.settings), str(files.vk), str(files.srs)))
            except Exception as exc:  # EZKL raises (instead of returning False) for bad proofs
                log.info("verification failed (%s)", type(exc).__name__)
                ok = False
        if not ok:
            return dict(INVALID)
        holds = bit == 1
        return {"valid": True, "claim_holds": holds,
                "claim": files.cfg["claim_text_holds"] if holds else files.cfg["claim_text_fails"]}
