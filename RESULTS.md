# Results and interpretation

## Completed experiments

| Run | Evaluation set | Precision | Recall | mAP50 | mAP50-95 | Decision |
|---|---|---:|---:|---:|---:|---|
| A1: full image | Internal development test (701 images) | 0.841 | 0.815 | 0.873 | 0.568 | Deployable preprocessing baseline |
| A2: background removal | Internal development validation | 0.792 | 0.711 | 0.794 | 0.514 | Rejected |
| A3: oracle crop | Internal development validation | 0.883 | 0.741 | 0.866 | 0.784 | Insight only; not deployable |
| A1: full image | Historical external NSL test (label mapping now superseded) | 0.458 | 0.313 | 0.290 | 0.144 | Strong domain shift; do not compare directly |
| C1: combined training | Same historical external test | 0.999 | 1.000 | 0.995 | 0.974 | Requires clean re-evaluation before any claim |
| A1: full image | Exact-hash-clean external test, 23 shared letters (3,480 images) | 0.475 | 0.315 | 0.291 | 0.145 | Domain shift remains substantial |
| C1: combined training | Exact-hash-clean external test, 23 shared letters (3,480 images) | 0.999 | 0.957 | 0.957 | 0.934 | Invalid as final C result: external Y images were trained under X |

## External evaluation integrity status

The external alphanumeric split audit found **17 exact cross-split image
pairs**. It also found **422,239 dHash near-duplicate candidates** at a
distance threshold of 5; these are screening candidates, not confirmed
duplicates. Signer metadata was unavailable, so signer independence cannot be
verified.

The source `dataset.yaml` defines 32 labels: 9 digits and **23 letters**; it
does not include `x`. The external A1 and C1 rows above are therefore
historical benchmark results, not evidence of leakage-free generalization and
not directly comparable to the corrected 23-letter test. Replace them with an
exact-hash-clean test result using `scripts/prepare_exact_clean_external_test.py`
and `scripts/evaluate_models.py`. Retain the near-duplicate and signer
limitations alongside the new values.

### Exact-clean external result (authoritative external comparison)

The exact-clean builder removed 9 test images that had exact matches in the
external train or validation splits. The retained test set contains 3,480
images over the 23 alphabet classes shared with the 137-class model. A1
remained low (mAP50 **0.291**, mAP50-95 **0.145**), confirming that its poor
cross-dataset performance is not explained by those nine exact overlaps.

C1 achieved mAP50 **0.957** and mAP50-95 **0.934** on this exact-clean test,
but it achieved zero recall and zero mAP for the **Y** class (154 images),
predicting X for every one. This is not a normal visual error: the C1 dataset
builder incorrectly assumed a 33-class source order and mapped raw source ID
31 to X. The public `dataset.yaml` defines only 32 classes and identifies raw
source ID 31 as Y. Therefore, C1 was trained with external Y images labelled
as X. Its aggregate C1 score is not a valid final result. A corrected C2
training run must read the source YAML rather than reconstruct the label list.
Even after C2, the 422,239 near-duplicate candidates and missing signer
metadata mean an external result is evidence after exact-overlap removal, not
proof of fully independent real-world generalization.

## Decisions

- **Preprocessing:** use full images. It is the strongest deployable option because it needs no ground-truth crop at runtime.
- **Model for the prototype:** retain A1 until corrected C2 has been trained and checked. `C1_best.pt` has an external X/Y mapping defect and must not be used to demonstrate Y.
- **A2:** rejected because segmentation-based background removal reduced internal validation mAP50-95.
- **A3:** not deployable because its image crop uses the ground-truth annotation.

## Required caution

The original dataset has known duplicate/signing-session limitations, and signer identities are unavailable. The external C1 score is unusually high. Do not claim leakage-free generalization until the exact-hash-clean re-evaluation is completed and retained with the audit report.

The live system recognises supported **isolated signs**, not continuous sentences or unrestricted Nigerian Sign Language.
