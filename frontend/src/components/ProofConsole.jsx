import { useState } from 'react'

const truncate = (s, head = 56, tail = 16) => (s.length > head + tail + 3 ? `${s.slice(0, head)}…${s.slice(-tail)}` : s)

export default function ProofConsole({ payload }) {
  const [copied, setCopied] = useState(false)
  const full = payload.proof.hex_proof ?? JSON.stringify(payload.proof)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(full)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      setCopied(false)
    }
  }
  return (
    <section className="card console" aria-label="Proof output">
      <div className="card-head">
        <h2>Proof</h2>
        <button type="button" className="ghost" onClick={copy}>
          {copied ? 'Copied' : 'Copy proof'}
        </button>
      </div>
      <pre className="mono" data-testid="proof-hex">{truncate(full)}</pre>
      <p className="label">Public output (the claim bit, nothing else)</p>
      <pre className="mono" data-testid="public-output">{JSON.stringify(payload.public_output)}</pre>
    </section>
  )
}
