"""Phase 4: the verifier API. It checks proofs and never sees raw data: its only route accepts
{ domain, proof, public_output }, and any extra field is rejected with 400.

    python server/app.py                 # http://127.0.0.1:5002
    python server/app.py --host 0.0.0.0  # only if the verifier runs on another machine for the demo
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server.routes.verify import bp  # noqa: E402
from server.verifier import Verifier  # noqa: E402

DEFAULT_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]  # Vite dev server


def create_app(all_cfg: dict | None = None, root: Path = ROOT, allowed_origins=None) -> Flask:
    all_cfg = all_cfg or json.loads((root / "config" / "domains.json").read_text())
    origins = set(allowed_origins or os.environ.get("ZK_FRONTEND_ORIGINS", ",".join(DEFAULT_ORIGINS)).split(","))
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    app.config["VERIFIER"] = Verifier(all_cfg, root)
    app.register_blueprint(bp)

    @app.after_request
    def cors(resp):
        origin = request.headers.get("Origin")
        if origin in origins:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
            resp.headers["Vary"] = "Origin"
        return resp

    for code, msg in [(404, "not found"), (405, "method not allowed"), (413, "request too large")]:
        app.register_error_handler(code, lambda _e, c=code, m=msg: (jsonify({"error": m}), c))
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ZK_VERIFIER_PORT", "5002")))
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"NOTE: verifier listening on {a.host}. It accepts only proofs, never raw records.")
    create_app().run(host=a.host, port=a.port, threaded=True, debug=False)
