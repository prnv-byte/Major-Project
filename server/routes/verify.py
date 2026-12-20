"""The ONLY route of the verifier API: POST /verify, accepting exactly { domain, proof, public_output }."""
from flask import Blueprint, current_app, jsonify, request

bp = Blueprint("verify", __name__)
FIELDS = {"domain", "proof", "public_output"}


def _error(msg: str, status: int = 400):
    return jsonify({"error": msg}), status


@bp.post("/verify")
def verify():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _error("body must be a JSON object")
    if set(body) != FIELDS:
        return _error("body must be exactly { domain, proof, public_output }")
    verifier = current_app.config["VERIFIER"]
    if not isinstance(body["domain"], str) or body["domain"] not in verifier.domains:
        return _error("unknown domain")
    if not isinstance(body["proof"], dict):
        return _error("proof must be a JSON object")
    if not isinstance(body["public_output"], list):
        return _error("public_output must be a list")
    return jsonify(verifier.verify(body["domain"], body["proof"], body["public_output"]))
