"""Phase 3: the LOCAL service. Handles raw records and proving. Bound to 127.0.0.1 only; never exposed to a network.

    python client/local_service.py            # serves http://127.0.0.1:5001

Routes:  GET /domains            frontend-safe config (no paths, no keys, no threshold, no raw data)
         POST /predict-and-prove { domain, record } -> { domain, proof, public_output }
Guards:  loopback peer only; Host must be a loopback name (DNS rebinding); a request with an Origin header is accepted
         only from the frontend's local origin(s); strict JSON body; 64 KB limit; one proof at a time.
Never logs or stores the record (see client/infer_and_prove.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from pathlib import Path

from flask import Flask, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_and_prove import ROOT, ProverError, RecordError, load_assets, prove_record  # noqa: E402

log = logging.getLogger("zkml.local_service")
LOCAL_PEERS = {"127.0.0.1", "::1"}
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
DEFAULT_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]  # Vite dev server
PORT = int(os.environ.get("ZK_LOCAL_PORT", "5001"))


def public_view(cfg: dict) -> dict:
    """The only part of the domain config the frontend may see."""
    return {k: cfg[k] for k in ["name", "display_name", "features", "claim_text_holds", "claim_text_fails", "disclaimer"]}


def create_app(all_cfg: dict | None = None, root: Path = ROOT, tmp_root=None, allowed_origins=None) -> Flask:
    all_cfg = all_cfg or json.loads((root / "config" / "domains.json").read_text())
    origins = set(allowed_origins or os.environ.get("ZK_FRONTEND_ORIGINS", ",".join(DEFAULT_ORIGINS)).split(","))
    assets = {d: load_assets(d, c, root) for d, c in all_cfg.items() if c.get("frozen")}
    if not assets:
        raise RuntimeError("No frozen domains found. Finish Phase 1 and Phase 2 first.")
    lock = threading.Lock()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

    def err(status: int, msg: str):
        return jsonify({"error": msg}), status

    @app.before_request
    def guard():
        if request.remote_addr not in LOCAL_PEERS:
            return err(403, "local service accepts loopback connections only")
        if request.host.rsplit(":", 1)[0] not in LOCAL_HOSTS and request.host not in LOCAL_HOSTS:
            return err(403, "unexpected Host header")
        origin = request.headers.get("Origin")
        if origin is not None and origin not in origins:
            return err(403, "origin not allowed")

    @app.after_request
    def cors(resp):
        origin = request.headers.get("Origin")
        if origin in origins:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
            resp.headers["Vary"] = "Origin"
        return resp

    @app.get("/domains")
    def domains():
        return jsonify({d: public_view(a.cfg) for d, a in assets.items()})

    @app.post("/predict-and-prove")
    def predict_and_prove():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or set(body) != {"domain", "record"}:
            return err(400, "body must be exactly { domain, record }")
        if body["domain"] not in assets:
            return err(400, "unknown domain")
        try:
            with lock:  # one proof at a time keeps memory and CPU predictable
                payload, _ = prove_record(assets[body["domain"]], body["record"], tmp_root)
        except RecordError as e:
            return err(400, str(e))
        except ProverError:
            return err(500, "proof generation failed")
        except Exception as exc:
            log.error("unexpected error (%s)", type(exc).__name__)
            return err(500, "proof generation failed")
        return jsonify(payload)

    @app.errorhandler(404)
    def not_found(_):
        return err(404, "not found")

    @app.errorhandler(405)
    def bad_method(_):
        return err(405, "method not allowed")

    @app.errorhandler(413)
    def too_large(_):
        return err(413, "request too large")

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    argparse.ArgumentParser(description="Local prover service (127.0.0.1 only; no --host option by design)").parse_args()
    if not os.path.isdir("/dev/shm") and "ZK_TMPDIR" not in os.environ:
        print("WARNING: no RAM-backed temp directory found; the witness (private inputs) will use the system temp "
              "directory briefly. Set ZK_TMPDIR to a RAM disk to avoid this.")
    create_app().run(host="127.0.0.1", port=PORT, threaded=True, debug=False)
