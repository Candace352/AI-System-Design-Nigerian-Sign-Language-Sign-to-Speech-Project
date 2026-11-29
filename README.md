# Nigerian Sign Language Sign-to-Speech with YOLO26

A reliable isolated-sign recognition prototype for Nigerian Sign Language
(NSL). A camera frame is processed by YOLO26, then a confidence and temporal
stability layer decides whether the label should be spoken.

> **Current status — C2 training is in progress.** The completed A1, A2, A3,
> data-integrity, external-evaluation, prototype, and deployment work is
> documented below. C2 is the corrected final comparison run.

## What is working now

```text
Webcam or image -> YOLO26 -> confidence filter -> stable-frame check -> speech/text output
```

- A local webcam prototype with a bounding box, label, confidence display,
  eight-frame stability requirement, cooldown, and optional speech output.
- A Gradio browser prototype and Dockerfile for a later cloud demonstration.
- Reusable scripts for split-integrity auditing, external evaluation, threshold
  calibration, and latency benchmarking.
- A reproducible Kaggle C2 preparation pipeline that reads the external
  dataset YAML rather than assuming a class order.

The system recognises the trained **isolated-sign vocabulary only**. It is not
a continuous-sign or full-sentence NSL translator.

## Key results so far

| Experiment | Evaluation | Precision | Recall | mAP50 | mAP50-95 | Decision |
|---|---|---:|---:|---:|---:|---|
| A1: full images | Internal development test, 701 images | 0.841 | 0.815 | 0.873 | 0.568 | Selected deployable baseline |
| A2: background removal | Internal validation | 0.792 | 0.711 | 0.794 | 0.514 | Rejected |
| A3: ground-truth crop | Internal validation | 0.883 | 0.741 | 0.866 | 0.784 | Oracle only; not deployable |
| A1: full images | Exact-hash-clean external test, 3,480 images / 23 letters | 0.475 | 0.315 | 0.291 | 0.145 | Clear domain shift |

### Why A1 is the deployable preprocessing choice

A2 reduced accuracy. A3 uses the true annotated sign crop, which does not
exist for a new webcam frame before detection. Full images are therefore the
strongest option that can actually run in the prototype.

## Integrity and external-evaluation status

The external alphanumeric data audit found 17 exact cross-split image pairs,
422,239 near-duplicate candidates at dHash distance <= 5, and no signer
metadata. Near-duplicate candidates are screening leads, not confirmed
duplicates; signer independence remains unverified.

We removed the 9 exact-overlap test images, leaving 3,480 compatible external
alphabet images. A1 still scored mAP50 **0.291**, so the weak transfer is not
explained by those exact overlaps.

### C1 is not the final model

An earlier combined-data C1 run incorrectly rebuilt the external class list by
hand. It assumed a nonexistent `x` class, so raw source class ID 31 — defined
as `y` by the dataset YAML — was trained as `X`. In the clean external test,
all 154 true Y images were predicted as X. Its otherwise high aggregate score
is therefore **not valid as the final result**.

### C2: the corrected run in progress

C2 fixes the source-label mapping by reading `dataset.yaml` directly. It
creates exact-hash-disjoint external train, validation, and test partitions,
then trains from A1 weights on original training data plus correctly mapped
external training data. When it finishes, C2 will be evaluated once on the
generated clean external test and replace C1 as the final comparison.

## Run the prototype locally

Place a selected checkpoint outside Git, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-demo.txt
python3 realtime_sign_to_speech.py --weights /path/to/final_best.pt --mute
```

Remove `--mute` only when you want speech. On macOS, grant the terminal Camera
permission in **System Settings -> Privacy & Security -> Camera**. Press `q`
in the video window to exit.

## Reproduce the main checks

Audit an external split:

```bash
python scripts/audit_split_integrity.py \
  --split train=/path/to/external/images/train \
  --split val=/path/to/external/images/val \
  --split test=/path/to/external/images/test \
  --out results/external_split_audit
```

Build the corrected C2 datasets:

```bash
python scripts/prepare_c2_corrected_dataset.py \
  --original /path/to/dev_full \
  --external /path/to/external/split_dataset \
  --source-data /path/to/external/dataset.yaml \
  --reference-data /path/to/dev_full/data.yaml \
  --out results/c2_corrected_data
```

Evaluate a completed checkpoint:

```bash
python scripts/evaluate_models.py \
  --model C2=/path/to/best.pt \
  --data results/c2_corrected_data/external_clean_test/data.yaml \
  --out results/c2_clean_external_eval \
  --device auto
```

## Repository guide

| Location | Purpose |
|---|---|
| `scripts/` | Auditing, data preparation, evaluation, calibration, and latency tools |
| `realtime_sign_to_speech.py` | Local webcam + speech prototype |
| `deployment/` | Gradio app and Dockerfile |
| `RESULTS.md` | Full results and careful interpretation |
| `docs/EXPERIMENT_LOG.md` | Chronological experiment decisions and evidence |
| `PROJECT_FINISH_CHECKLIST.md` | Remaining technical tasks |
| `docs/PHASE2_DIAGNOSTICS_LEGACY.md` | Preserved detailed Phase 2 diagnostics and figures |

Raw datasets, generated splits, Kaggle caches, checkpoints, and credentials are
excluded from Git. Any final report must state the remaining limitations:
unresolved near-duplicate candidates, absent signer metadata, isolated-sign
scope, and the C1 label-mapping defect.

## References

1. Kolawole, S., Osakuade, O., Saxena, N., & Olorisade, B. K. (2021).
   *Sign-to-Speech Model for Sign Language Understanding: A Case Study of
   Nigerian Sign Language.* [arXiv:2111.00995](https://arxiv.org/abs/2111.00995)
2. [Nigerian Sign Language Dataset — Lanfrica / Hugging Face](https://huggingface.co/datasets/Lanfrica/sign-to-speech-for-sign-language-understanding-a-case-study-of-nigerian-sign-language)
3. [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/)
