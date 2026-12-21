import { useCallback, useEffect, useState } from 'react'
import { getDomains, predictAndProve } from '../api/localService.js'
import { verifyProof } from '../api/verifier.js'
import DomainSelector from '../components/DomainSelector.jsx'
import ErrorPanel from '../components/ErrorPanel.jsx'
import InputForm from '../components/InputForm.jsx'
import ProofConsole from '../components/ProofConsole.jsx'
import ProofStatus from '../components/ProofStatus.jsx'
import ResultCard from '../components/ResultCard.jsx'
import { emptyValues, toRecord, validateValues, valuesFromRecord } from '../lib/record.js'

const BUSY = ['proving', 'verifying']

function describeError(err, where) {
  if (where === 'local') {
    if (err.kind === 'unreachable')
      return { title: 'Local prover not reachable on this device', message: 'Start it with “python client/local_service.py”, then retry. Your details have not been sent anywhere.' }
    if (err.status === 400) return { title: 'Please check your details', message: err.message }
    return { title: 'Proof generation failed on this device', message: 'The prover reported an error. Nothing was sent to the verifier.' }
  }
  if (err.kind === 'unreachable')
    return { title: 'Verifier not reachable', message: 'The proof is ready. Start the verifier (“python server/app.py”) and retry; you do not need to enter anything again.' }
  return { title: 'The verifier rejected the request', message: err.message }
}

export default function Home() {
  const [phase, setPhase] = useState('loading') // loading | domains-error | ready | proving | proving-error | verifying | verify-error | done
  const [domains, setDomains] = useState(null)
  const [name, setName] = useState(null)
  const [values, setValues] = useState({})
  const [errors, setErrors] = useState({})
  const [payload, setPayload] = useState(null)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [manifest, setManifest] = useState({})

  const loadDomains = useCallback(async () => {
    setPhase('loading')
    try {
      const d = await getDomains()
      const first = Object.keys(d)[0]
      setDomains(d)
      setName(first)
      setValues(emptyValues(d[first]))
      setPhase('ready')
    } catch (e) {
      setError(describeError(e, 'local'))
      setPhase('domains-error')
    }
  }, [])

  useEffect(() => {
    loadDomains()
    fetch('/samples/manifest.json')
      .then((r) => (r.ok ? r.json() : {}))
      .then(setManifest)
      .catch(() => {})
  }, [loadDomains])

  const domain = domains && name ? domains[name] : null
  const busy = BUSY.includes(phase)

  const resetOutput = () => {
    setPayload(null)
    setResult(null)
    setError(null)
    setErrors({})
  }

  const chooseDomain = (n) => {
    setName(n)
    setValues(emptyValues(domains[n]))
    resetOutput()
    setPhase('ready')
  }

  const loadSample = async (sample) => {
    try {
      const r = await fetch(`/samples/${name}/${sample}.json`)
      if (r.ok) setValues(valuesFromRecord(domain.features, await r.json()))
    } catch {
      // examples are optional
    }
  }

  const verify = async (p) => {
    setPhase('verifying')
    try {
      setResult(await verifyProof(p))
      setPhase('done')
    } catch (e) {
      setError(describeError(e, 'verifier'))
      setPhase('verify-error')
    }
  }

  const submit = async () => {
    const found = validateValues(domain.features, values)
    setErrors(found)
    if (Object.keys(found).length) return
    resetOutput()
    setPhase('proving')
    let p
    try {
      p = await predictAndProve(name, toRecord(domain.features, values)) // raw record goes ONLY to the local prover
    } catch (e) {
      setError(describeError(e, 'local'))
      setPhase('proving-error')
      return
    }
    setPayload(p)
    await verify(p) // only { domain, proof, public_output } is relayed (see api/verifier.js)
  }

  return (
    <main className="page">
      <header>
        <h1>Prove a risk claim without sharing your data</h1>
        <p className="muted">
          Your record is processed on this device. Only a zero-knowledge proof of the claim goes to the verifier.
        </p>
      </header>

      {phase === 'loading' && <p className="muted" aria-live="polite">Connecting to the local prover…</p>}
      {phase === 'domains-error' && (
        <ErrorPanel {...error} actionLabel="Retry" onAction={loadDomains} />
      )}

      {domain && (
        <>
          <DomainSelector domains={domains} value={name} onChange={chooseDomain} disabled={busy} />
          <InputForm
            key={name}
            domain={domain}
            values={values}
            errors={errors}
            disabled={busy}
            samples={manifest[name]}
            onChange={(f, v) => setValues((cur) => ({ ...cur, [f]: v }))}
            onSubmit={submit}
            onLoadSample={loadSample}
          />
          <ProofStatus phase={phase} />
          {phase === 'proving-error' && (
            <ErrorPanel {...error} actionLabel="Try again" onAction={submit} />
          )}
          {phase === 'verify-error' && (
            <ErrorPanel {...error} actionLabel="Retry verification" onAction={() => verify(payload)} />
          )}
          {payload && <ProofConsole payload={payload} />}
          {result && <ResultCard result={result} disclaimer={domain.disclaimer} />}
        </>
      )}
    </main>
  )
}
