import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import App from '../App.jsx'
import { DOMAINS, PAYLOAD, URL_DOMAINS, URL_PROVE, URL_VERIFY, installFetch } from './helpers.js'

const ok = (json) => () => ({ json })
const down = () => { throw new TypeError('Failed to fetch') }
const base = { [URL_DOMAINS]: ok(DOMAINS), [URL_PROVE]: ok(PAYLOAD) }

async function fillAndSubmit(user, income = '73.5') {
  await user.type(await screen.findByLabelText(/Income level/), income)
  await user.selectOptions(screen.getByLabelText(/Segment/), 'y')
  await user.click(screen.getByRole('button', { name: /Generate proof/ }))
}

describe('form and privacy', () => {
  it('renders the form from the fetched schema with the on-device label', async () => {
    installFetch(base)
    render(<App />)
    expect(await screen.findByLabelText(/Income level/)).toBeInTheDocument()
    expect(screen.getByText(/Stays on this device/)).toBeInTheDocument()
    expect(screen.getByLabelText(/Extra score/)).toBeInTheDocument()
    expect(screen.getByText(/optional/)).toBeInTheDocument()
  })

  it('sends the record only to the local prover and exactly { domain, proof, public_output } to the verifier', async () => {
    const calls = installFetch({ ...base, [URL_VERIFY]: ok({ valid: true, claim_holds: true, claim: DOMAINS.alpha.claim_text_holds }) })
    const user = userEvent.setup()
    render(<App />)
    await fillAndSubmit(user)
    await screen.findByTestId('result-holds')
    const prove = calls.find((c) => c.key.includes('predict-and-prove'))
    expect(prove.body).toEqual({ domain: 'alpha', record: { income_level: 73.5, segment: 'y', extra_score: null } })
    const verify = calls.find((c) => c.key.includes('/verify'))
    expect(Object.keys(verify.body).sort()).toEqual(['domain', 'proof', 'public_output'])
    expect(verify.raw).not.toContain('73.5')
    expect(verify.raw).not.toContain('record')
  })
})

describe('three result states', () => {
  it('verified and claim holds', async () => {
    installFetch({ ...base, [URL_VERIFY]: ok({ valid: true, claim_holds: true, claim: DOMAINS.alpha.claim_text_holds }) })
    const user = userEvent.setup()
    render(<App />)
    await fillAndSubmit(user)
    const card = await screen.findByTestId('result-holds')
    expect(card).toHaveTextContent('✓')
    expect(card).toHaveTextContent('Verified')
    expect(card).toHaveTextContent(DOMAINS.alpha.claim_text_holds)
    expect(card).toHaveTextContent('Demonstration only. Alpha.')
    expect(screen.getByTestId('proof-hex')).toBeInTheDocument()
  })

  it('verified and claim does NOT hold is shown as a verified result, not a pass and not an error', async () => {
    installFetch({ ...base, [URL_VERIFY]: ok({ valid: true, claim_holds: false, claim: DOMAINS.alpha.claim_text_fails }) })
    const user = userEvent.setup()
    render(<App />)
    await fillAndSubmit(user)
    const card = await screen.findByTestId('result-fails')
    expect(card).toHaveTextContent(DOMAINS.alpha.claim_text_fails)
    expect(card).toHaveTextContent(/not an error/)
    expect(screen.queryByTestId('result-holds')).toBeNull()
    expect(screen.queryByTestId('result-invalid')).toBeNull()
  })

  it('invalid proof', async () => {
    installFetch({ ...base, [URL_VERIFY]: ok({ valid: false, claim_holds: null, claim: null }) })
    const user = userEvent.setup()
    render(<App />)
    await fillAndSubmit(user)
    const card = await screen.findByTestId('result-invalid')
    expect(card).toHaveTextContent('✕')
    expect(card).toHaveTextContent('Invalid proof')
    expect(card).not.toHaveTextContent('below the threshold')
  })
})

describe('errors', () => {
  it('local prover unreachable at load: explicit error state with retry', async () => {
    let up = false
    installFetch({ [URL_DOMAINS]: () => (up ? { json: DOMAINS } : down()) })
    const user = userEvent.setup()
    render(<App />)
    expect(await screen.findByText('Local prover not reachable on this device')).toBeInTheDocument()
    up = true
    await user.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByLabelText(/Income level/)).toBeInTheDocument()
  })

  it('local prover unreachable when proving: nothing is sent to the verifier', async () => {
    const calls = installFetch({ [URL_DOMAINS]: ok(DOMAINS), [URL_PROVE]: down, [URL_VERIFY]: ok({}) })
    const user = userEvent.setup()
    render(<App />)
    await fillAndSubmit(user)
    expect(await screen.findByText('Local prover not reachable on this device')).toBeInTheDocument()
    expect(calls.some((c) => c.key.includes('/verify'))).toBe(false)
  })

  it('verifier unreachable: retry verifies again without proving again', async () => {
    let up = false
    const calls = installFetch({
      ...base,
      [URL_VERIFY]: () => (up ? { json: { valid: true, claim_holds: true, claim: DOMAINS.alpha.claim_text_holds } } : down()),
    })
    const user = userEvent.setup()
    render(<App />)
    await fillAndSubmit(user)
    expect(await screen.findByText('Verifier not reachable')).toBeInTheDocument()
    up = true
    await user.click(screen.getByRole('button', { name: 'Retry verification' }))
    await screen.findByTestId('result-holds')
    expect(calls.filter((c) => c.key.includes('predict-and-prove'))).toHaveLength(1)
    expect(calls.filter((c) => c.key.includes('/verify'))).toHaveLength(2)
  })

  it('shows the local service message for a 400', async () => {
    installFetch({ ...base, [URL_PROVE]: () => ({ status: 400, json: { error: 'income_level must be between 0 and 100' } }) })
    const user = userEvent.setup()
    render(<App />)
    await fillAndSubmit(user, '50')
    expect(await screen.findByText('income_level must be between 0 and 100')).toBeInTheDocument()
  })

  it('validates inline and does not call the prover when invalid', async () => {
    const calls = installFetch({ ...base, [URL_VERIFY]: ok({}) })
    const user = userEvent.setup()
    render(<App />)
    await fillAndSubmit(user, '500')
    expect(await screen.findByText('Between 0 and 100')).toBeInTheDocument()
    expect(calls.some((c) => c.key.includes('predict-and-prove'))).toBe(false)
  })
})

describe('domains', () => {
  it('switching domain swaps the fields and the disclaimer', async () => {
    installFetch({ ...base, [URL_VERIFY]: ok({ valid: true, claim_holds: false, claim: DOMAINS.beta.claim_text_fails }) })
    const user = userEvent.setup()
    render(<App />)
    await screen.findByLabelText(/Income level/)
    await user.click(screen.getByRole('tab', { name: 'Beta risk' }))
    expect(await screen.findByLabelText(/Glucose level/)).toBeInTheDocument()
    expect(screen.queryByLabelText(/Income level/)).toBeNull()
  })

  it('shows the pipeline once proving starts', async () => {
    let release
    installFetch({ ...base, [URL_PROVE]: () => new Promise((r) => { release = () => r({ json: PAYLOAD }) }), [URL_VERIFY]: ok({ valid: true, claim_holds: true, claim: 'c' }) })
    const user = userEvent.setup()
    render(<App />)
    await fillAndSubmit(user)
    const list = await screen.findByRole('list', { name: 'Progress' })
    expect(list).toHaveTextContent('Local inference')
    expect(list).toHaveTextContent('on this device')
    expect(screen.getByRole('button', { name: /Generate proof/ })).toBeDisabled()
    release()
    await waitFor(() => expect(screen.getByTestId('result-holds')).toBeInTheDocument())
  })
})
