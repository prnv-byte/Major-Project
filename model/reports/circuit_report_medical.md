# Circuit correctness report: Diabetes risk

> Demonstration only. Not a medical diagnosis.

## Circuit settings
- ezkl 23.0.5; input scale 9, parameter scale 16, logrows 10
- Visibility: input private, parameters fixed (weights pinned in vk.key), output public (claim bit only)
- SRS: ezkl_public_srs
- Scales were chosen on train + validation records only; this comparison uses the full test split (116 records)

## Scores (test-only circuit vs PyTorch, logit units)
- Tolerance (declared in advance): 0.01
- Max absolute error: 2.42e-03; mean absolute error: 5.05e-04
- Records outside tolerance (including witness failures): 0

## Decisions (shipped claim-only circuit vs PyTorch)
- Claim agreement: 116 of 116 (100.00%)
- Test-only variant and shipped circuit disagree on 0 records

| Test record | PyTorch logit | Circuit logit | Distance to threshold | Circuit claim |
|---|---|---|---|---|
| none | | | | |

## Records closest to the threshold
Threshold logit: -0.9445. Records within the circuit's maximum score error of the threshold: 0 of 116.

| Test record | PyTorch logit | Circuit logit | Distance to threshold |
|---|---|---|---|
| 16 | -0.9475 | -0.9464 | 0.0031 |
| 61 | -0.9763 | -0.9763 | 0.0319 |
| 101 | -0.9104 | -0.9102 | 0.0341 |
| 38 | -0.8870 | -0.8858 | 0.0575 |
| 24 | -1.0278 | -1.0282 | 0.0834 |

## Proof sample (shipped circuit)
- Real proofs generated and verified: 10; the claim read from each proof's public instance matched the PyTorch claim
- Informal timing on this machine: mean prove 2.55 s, mean verify 0.026 s, proof size about 62082 bytes

## Notes
- Imputation and one-hot encoding happen outside the circuit; standardisation is inside it. The proof does not show the input is genuine.
- Quantisation can flip the decision for records very close to the threshold; any such record is listed above.
