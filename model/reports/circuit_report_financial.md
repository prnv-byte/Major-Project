# Circuit correctness report: Credit risk

> Demonstration only. Not a credit decision.

## Circuit settings
- ezkl 23.0.5; input scale 4, parameter scale 20, logrows 12
- Visibility: input private, parameters fixed (weights pinned in vk.key), output public (claim bit only)
- SRS: ezkl_public_srs
- Scales were chosen on train + validation records only; this comparison uses the full test split (150 records)

## Scores (test-only circuit vs PyTorch, logit units)
- Tolerance (declared in advance): 0.01
- Max absolute error: 2.30e-03; mean absolute error: 3.91e-04
- Records outside tolerance (including witness failures): 0

## Decisions (shipped claim-only circuit vs PyTorch)
- Claim agreement: 150 of 150 (100.00%)
- Test-only variant and shipped circuit disagree on 0 records

| Test record | PyTorch logit | Circuit logit | Distance to threshold | Circuit claim |
|---|---|---|---|---|
| none | | | | |

## Records closest to the threshold
Threshold logit: -0.8001. Records within the circuit's maximum score error of the threshold: 0 of 150.

| Test record | PyTorch logit | Circuit logit | Distance to threshold |
|---|---|---|---|
| 121 | -0.7858 | -0.7867 | 0.0143 |
| 2 | -0.8410 | -0.8413 | 0.0409 |
| 31 | -0.6992 | -0.6993 | 0.1009 |
| 50 | -0.6958 | -0.6963 | 0.1043 |
| 127 | -0.6877 | -0.6890 | 0.1125 |

## Proof sample (shipped circuit)
- Real proofs generated and verified: 10; the claim read from each proof's public instance matched the PyTorch claim
- Informal timing on this machine: mean prove 1.26 s, mean verify 0.012 s, proof size about 26890 bytes

## Notes
- Imputation and one-hot encoding happen outside the circuit; standardisation is inside it. The proof does not show the input is genuine.
- Quantisation can flip the decision for records very close to the threshold; any such record is listed above.
