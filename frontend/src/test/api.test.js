import { describe, expect, it } from 'vitest'
import { verifierBody } from '../api/verifier.js'

describe('verifier request body', () => {
  it('contains exactly domain, proof and public_output, whatever else is passed in', () => {
    const body = verifierBody({ domain: 'd', proof: { a: 1 }, public_output: [['01']], record: { secret: 1 }, claim: 'holds' })
    expect(Object.keys(body)).toEqual(['domain', 'proof', 'public_output'])
  })
})
