import { requestJson } from './http.js'

// The ONLY place the raw record is ever sent: the prover running on this device (127.0.0.1).
const BASE = import.meta.env.VITE_LOCAL_URL ?? 'http://127.0.0.1:5001'

export const getDomains = () => requestJson(`${BASE}/domains`)

export const predictAndProve = (domain, record) =>
  requestJson(`${BASE}/predict-and-prove`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ domain, record }),
  })
