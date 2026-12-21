export const labelOf = (name) => {
  const s = name.replace(/_/g, ' ')
  return s.charAt(0).toUpperCase() + s.slice(1)
}

export const emptyValues = (domain) => Object.fromEntries(domain.features.map((f) => [f.name, '']))

/** Inline validation mirroring the schema; the local service validates again. Returns { feature: message }. */
export function validateValues(features, values) {
  const errors = {}
  for (const f of features) {
    const v = String(values[f.name] ?? '').trim()
    if (v === '') {
      if (!f.nullable) errors[f.name] = 'Required'
      continue
    }
    if (f.type === 'number') {
      const n = Number(v)
      if (!Number.isFinite(n)) errors[f.name] = 'Enter a number'
      else if (n < f.min || n > f.max) errors[f.name] = `Between ${f.min} and ${f.max}`
    } else if (!f.options.some((o) => o.value === v)) {
      errors[f.name] = 'Choose an option'
    }
  }
  return errors
}

export function toRecord(features, values) {
  const record = {}
  for (const f of features) {
    const v = String(values[f.name] ?? '').trim()
    record[f.name] = v === '' ? null : f.type === 'number' ? Number(v) : v
  }
  return record
}

export const valuesFromRecord = (features, record) =>
  Object.fromEntries(features.map((f) => [f.name, record[f.name] == null ? '' : String(record[f.name])]))
