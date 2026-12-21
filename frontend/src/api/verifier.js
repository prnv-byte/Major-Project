import { requestJson } from './http.js'

// This module never imports or receives the raw record. It sends exactly { domain, proof, public_output }.
const BASE = import.meta.env.VITE_VERIFIER_URL ?? 'http://127.0.0.1:5002'

export const verifierBody = (p) => ({ domain: p.domain, proof: p.proof, public_output: p.public_output })

export const verifyProof = (payload) =>
  requestJson(`${BASE}/verify`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(verifierBody(payload)),
  })
