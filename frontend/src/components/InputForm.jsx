import { labelOf } from '../lib/record.js'

export default function InputForm({ domain, values, errors, onChange, onSubmit, disabled, samples, onLoadSample }) {
  return (
    <form
      className="card local"
      onSubmit={(e) => {
        e.preventDefault()
        onSubmit()
      }}
      noValidate
    >
      <div className="card-head">
        <h2>Your details</h2>
        <span className="badge local-badge" title="The record is sent only to the prover on this device">
          <span aria-hidden="true">🔒</span> Stays on this device
        </span>
      </div>

      {samples?.length > 0 && (
        <label className="field">
          <span>Load example (public dataset row)</span>
          <select defaultValue="" disabled={disabled} onChange={(e) => e.target.value && onLoadSample(e.target.value)}>
            <option value="">Choose an example…</option>
            {samples.map((s) => (
              <option key={s} value={s}>
                {labelOf(s)}
              </option>
            ))}
          </select>
        </label>
      )}

      <div className="grid">
        {domain.features.map((f) => {
          const id = `f-${f.name}`
          return (
            <label key={f.name} className="field" htmlFor={id}>
              <span>
                {f.label ?? labelOf(f.name)}
                {f.nullable && <em className="hint"> (optional)</em>}
              </span>
              {f.type === 'number' ? (
                <input
                  id={id}
                  inputMode="decimal"
                  autoComplete="off"
                  value={values[f.name] ?? ''}
                  disabled={disabled}
                  placeholder={`${f.min} – ${f.max}`}
                  aria-invalid={Boolean(errors[f.name])}
                  onChange={(e) => onChange(f.name, e.target.value)}
                />
              ) : (
                <select
                  id={id}
                  value={values[f.name] ?? ''}
                  disabled={disabled}
                  aria-invalid={Boolean(errors[f.name])}
                  onChange={(e) => onChange(f.name, e.target.value)}
                >
                  <option value="">Select…</option>
                  {f.options.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              )}
              {errors[f.name] && <small className="error-text">{errors[f.name]}</small>}
            </label>
          )
        })}
      </div>

      <button type="submit" className="primary" disabled={disabled}>
        Generate proof &amp; verify
      </button>
    </form>
  )
}
