# Experiment log

This log records decisions that materially affect interpretation. It is not a
substitute for the Kaggle run artefacts; retain those with the submission.

## A1 — full-image baseline

- Architecture: YOLO26n.
- Internal development test: precision 0.841, recall 0.815, mAP50 0.873,
  mAP50-95 0.568.
- Decision: deployable preprocessing baseline.

## A2 — background removal

- Internal validation: precision 0.792, recall 0.711, mAP50 0.794,
  mAP50-95 0.514.
- Decision: rejected because it degraded performance.

## A3 — ground-truth crop

- Internal validation: precision 0.883, recall 0.741, mAP50 0.866,
  mAP50-95 0.784.
- Decision: oracle diagnostic only: a webcam does not supply a ground-truth
  crop before detection.

## External integrity audit

- Image counts: train 23,507; validation 5,037; test 5,038.
- Exact cross-split pairs: 17.
- Near-duplicate candidates: 422,239 at dHash Hamming distance <= 5.
- Signer independence: cannot be verified because metadata was absent.
- Exact-clean test: 9 exact-overlap test images removed; 3,480 compatible
  alphabet images remain.

## A1 external result

On the exact-clean external test: precision 0.475, recall 0.315, mAP50 0.291,
and mAP50-95 0.145. This indicates substantial domain shift.

## C1 diagnosis

C1's data-preparation notebook manually created a 33-class source sequence.
The actual source YAML has 32 classes and identifies raw class 31 as Y. The
manual sequence treated raw class 31 as X. C1 therefore trained external Y
images under target X. On the exact-clean test, all 154 Y images were predicted
as X. C1's aggregate result is diagnostic evidence, not a final metric.

## C2 — corrected run

C2 reads the external YAML class list and creates exact-hash-disjoint external
train, validation and test partitions. It starts from A1 weights, trains on
original training data plus corrected external training data, and is evaluated
once on the generated clean external test. Its metric is pending.
