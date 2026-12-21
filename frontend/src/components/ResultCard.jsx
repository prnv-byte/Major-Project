// Three distinct states. A valid proof of "not below the threshold" is a verified result, never a failure and never a pass.
export default function ResultCard({ result, disclaimer }) {
  let kind, icon, title
  if (!result.valid) {
    kind = 'invalid'
    icon = '✕'
    title = 'Invalid proof'
  } else if (result.claim_holds) {
    kind = 'holds'
    icon = '✓'
    title = 'Verified'
  } else {
    kind = 'fails'
    icon = '✓'
    title = 'Verified'
  }
  return (
    <section className={`card result ${kind}`} data-testid={`result-${kind}`} aria-live="polite">
      <div className="result-title">
        <span className="result-icon" aria-hidden="true">
          {icon}
        </span>
        <h2>{title}</h2>
      </div>
      {kind === 'invalid' ? (
        <p>The proof did not verify, so nothing can be concluded from it.</p>
      ) : (
        <>
          <p className="claim">{result.claim}</p>
          {kind === 'fails' && <p className="muted">This is a verified result, not an error.</p>}
        </>
      )}
      <p className="disclaimer">{disclaimer}</p>
    </section>
  )
}
