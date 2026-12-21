import { vi } from 'vitest'

export const DOMAINS = {
  alpha: {
    name: 'alpha', display_name: 'Alpha risk', disclaimer: 'Demonstration only. Alpha.',
    claim_text_holds: 'Alpha risk is below the threshold', claim_text_fails: 'Alpha risk is not below the threshold',
    features: [
      { name: 'income_level', type: 'number', min: 0, max: 100 },
      { name: 'segment', type: 'category', options: [{ value: 'x', label: 'x' }, { value: 'y', label: 'y' }] },
      { name: 'extra_score', type: 'number', min: 0, max: 10, nullable: true },
    ],
  },
  beta: {
    name: 'beta', display_name: 'Beta risk', disclaimer: 'Demonstration only. Beta.',
    claim_text_holds: 'Beta risk is below the threshold', claim_text_fails: 'Beta risk is not below the threshold',
    features: [{ name: 'glucose_level', type: 'number', min: 40, max: 300 }],
  },
}
export const PAYLOAD = { domain: 'alpha', proof: { hex_proof: '0x' + 'ab'.repeat(200), instances: [['01' + '00'.repeat(31)]], proof: [1, 2] }, public_output: [['01' + '00'.repeat(31)]] }

const L = 'http://127.0.0.1:5001', V = 'http://127.0.0.1:5002'
export const URL_DOMAINS = `GET ${L}/domains`, URL_PROVE = `POST ${L}/predict-and-prove`, URL_VERIFY = `POST ${V}/verify`

/** handlers: { 'METHOD url': (body) => ({ status?, json }) | throws to simulate "service not reachable" }. */
export function installFetch(handlers) {
  const calls = []
  globalThis.fetch = vi.fn(async (url, opts = {}) => {
    const key = `${opts.method ?? 'GET'} ${url}`
    const body = opts.body ? JSON.parse(opts.body) : undefined
    calls.push({ key, body, raw: opts.body })
    const h = handlers[key]
    if (!h) return { ok: false, status: 404, json: async () => ({}) }
    const out = await h(body)
    const status = out.status ?? 200
    return { ok: status < 400, status, json: async () => out.json }
  })
  return calls
}
