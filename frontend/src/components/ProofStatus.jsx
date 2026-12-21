const STEPS = [
  { key: 'inference', label: 'Local inference', side: 'local' },
  { key: 'proof', label: 'Proof generation', side: 'local' },
  { key: 'verify', label: 'Verification', side: 'verifier' },
]

// Inference and proving are one request to the local prover, so they share a state: they run together.
const STATES = {
  proving: ['active', 'active', 'pending'],
  'proving-error': ['error', 'error', 'pending'],
  verifying: ['done', 'done', 'active'],
  'verify-error': ['done', 'done', 'error'],
  done: ['done', 'done', 'done'],
}
const MARK = { pending: '○', active: '…', done: '✓', error: '✕' }
const WORD = { pending: 'waiting', active: 'running', done: 'done', error: 'failed' }

export default function ProofStatus({ phase }) {
  const states = STATES[phase]
  if (!states) return null
  return (
    <ol className="pipeline" aria-label="Progress" aria-live="polite">
      {STEPS.map((s, i) => (
        <li key={s.key} className={`step ${s.side} ${states[i]}`}>
          <span className="mark" aria-hidden="true">
            {MARK[states[i]]}
          </span>
          <span className="step-label">{s.label}</span>
          <span className="step-state">
            {WORD[states[i]]}
            {s.side === 'local' ? ' · on this device' : ''}
          </span>
        </li>
      ))}
    </ol>
  )
}
