# Nigerian Sign Language Sign-to-Speech Using YOLO26

## 1. The problem

Nigerian Sign Language (NSL) users can face a communication barrier when the
person they are speaking with does not know NSL. A sign-to-speech system could
help in simple, supported situations by recognising a performed sign and
speaking its label. The engineering challenge is not merely to obtain a high
accuracy number on familiar images: the system must avoid speaking unstable or
incorrect predictions, and its evaluation must be honest about leakage,
dataset shift, and deployment limits.

This project builds a **real-time, isolated-sign** NSL recognition prototype
with YOLO26. It does not claim to translate full sentences, continuous signing,
facial expression, grammar, or conversational context.

## 2. Proposed solution

The system detects one supported sign from a camera frame, then uses a
reliability layer before emitting speech.

```text
Camera frame
    -> YOLO26 detection and class prediction
    -> confidence threshold
    -> same label observed across consecutive frames
    -> cooldown against repeated speech
    -> text-to-speech output
```

The live prototype displays the predicted label, confidence, and bounding box.
It requires a confidence of at least 0.65 and the same prediction for eight
consecutive frames before speaking. These are conservative initial operating
rules; the final confidence threshold will be calibrated on validation data,
never on the test set.

## 3. Technical task and data

The task is multi-class object detection: for each image, the model predicts a
sign class, a bounding box for the signing region, and a confidence score. The
original NSL collection contains 137 sign classes, including alphabet signs,
words, and phrases. The original images show variation in signer appearance,
backgrounds, lighting, framing, and class frequency.

The project also uses a public NSL alphanumeric dataset for external testing
and compatible-data training. Its YAML file defines 32 labels: digits 1–9 and
23 letters. It does not contain an `x` class. This detail became essential
during the corrected C2 experiment described below.

The detailed early exploratory analysis, figures, bounding-box diagnostics, and
source-dataset inspection remain available in
[Phase 2 diagnostics](docs/PHASE2_DIAGNOSTICS_LEGACY.md).

## 4. Data hygiene and split integrity

Image detection is not a tabular feature problem, so raw-pixel VIF, generic
imputation, and PCA would not be meaningful substitutes for data controls.
The project-specific equivalents are annotation checks, class-frequency review,
bounding-box geometry checks, duplicate detection, split isolation, and
training-only augmentation.

### Original-data controls

- The diagnostic audit inspected image/annotation pairing, extracted boxes,
  image dimensions, annotation coverage, class imbalance, and unusual box
  geometry.
- The original 137-class development data were prepared into separate train,
  validation, and test partitions for the A1/A2/A3 experiments.
- Training transformations are applied by YOLO only to the training partition;
  validation and test sets are not used to fit preprocessing choices.

### External-data audit

Before external evaluation, the public alphanumeric split was audited using
SHA-256 exact hashes and dHash candidate screening.

| Check | Finding | What it means |
|---|---:|---|
| External train images | 23,507 | Supplied training partition |
| External validation images | 5,037 | Supplied validation partition |
| External test images | 5,038 | Supplied test partition |
| Exact cross-split pairs | 17 | The supplied split contains real leakage |
| Near-duplicate candidates | 422,239 at dHash distance <= 5 | Candidates require review; not all are confirmed duplicates |
| Signer metadata | Not available | Signer-disjointness cannot be claimed |

To make a more defensible external test, every test image that exactly matched
an external training or validation image was removed. This removed 9 test
images and yielded a **3,480-image, 23-letter exact-hash-clean external test**.
This corrects exact overlap only. Near duplicates and signer independence remain
open limitations and are stated with every external result.

## 5. Preprocessing experiments

The question was whether recognition should use the full image, background
removal, or a crop around the annotated signing region.

| Run | Input representation | Precision | Recall | mAP50 | mAP50-95 | Decision |
|---|---|---:|---:|---:|---:|---|
| A1 | Full original image | 0.841 | 0.815 | 0.873 | 0.568 | Selected deployable baseline |
| A2 | Background removed | 0.792 | 0.711 | 0.794 | 0.514 | Rejected |
| A3 | Ground-truth sign-region crop | 0.883 | 0.741 | 0.866 | 0.784 | Oracle diagnostic only |

**Why A1 is selected:** Background removal did not improve performance.
Although A3 had the best mAP50-95, it uses the ground-truth bounding box to
crop the sign before classification. A real webcam frame does not have that
ground-truth box, so A3 cannot be used as the deployed preprocessing path.
Full images are the strongest option that can run honestly at inference time.

## 6. Model training strategy

### A1 baseline

A1 trains YOLO26n on the original NSL training split using full images. It is
the deployable internal baseline and the starting checkpoint for compatible
external-data adaptation.

### A2 and A3 ablations

A2 changes only the representation by removing background. A3 changes the
representation by cropping with annotation coordinates. Keeping the detector
family and core training setup consistent isolates the effect of preprocessing.

### C1: useful discovery, not a final model

C1 combined original NSL training images with compatible external images.
However, the first C1 data builder manually reconstructed a 33-class source
order and inserted a nonexistent `x` class. The source YAML actually has 32
classes, and raw source ID 31 is `y`. Consequently, C1 trained external Y
examples as target X.

The diagnosis was decisive: on the clean external test, **all 154 true Y
images were predicted as X**. C1's high aggregate score must therefore not be
presented as a valid final result or used as the final prototype checkpoint.

### C2: corrected compatible-data adaptation

C2 fixes the mapping defect by reading the external `dataset.yaml` directly.
It creates exact-hash-disjoint external train, validation, and test partitions;
starts from A1 weights; then trains on original training data plus correctly
mapped external training images. The recovered 40-epoch C2 run was evaluated
once on the generated clean external test.

## 7. Results and what they mean

### Internal A1 result

On the 701-image internal development test, A1 achieved precision **0.841**,
recall **0.815**, mAP50 **0.873**, and mAP50-95 **0.568**. This shows that the
full-image baseline works well within the original development distribution.

### External A1 result: domain shift

On the exact-hash-clean external test, A1 achieved:

| Metric | Value |
|---|---:|
| Precision | 0.475 |
| Recall | 0.315 |
| mAP50 | 0.291 |
| mAP50-95 | 0.145 |

The large drop from internal to external performance is evidence of domain
shift: changes in recording style, signer, background, camera framing, or
label convention affect transfer. Removing the nine exact test overlaps did
not eliminate the drop, so the weak A1 transfer cannot be attributed to those
exact duplicate images.

### C1 external result: not final

C1 achieved high aggregate metrics on the exact-clean set (mAP50 0.957 and
mAP50-95 0.934), but these are not valid final results because of the external
X/Y mapping defect. The per-class Y failure is retained as error-analysis
evidence, not hidden. C2 is the final corrected comparison.

### C2 external result: corrected compatible-data result

On the 3,480-image exact-hash-clean external test, C2 achieved:

| Metric | Value |
|---|---:|
| Precision | 0.999 |
| Recall | 1.000 |
| mAP50 | 1.000 |
| mAP50-95 | 0.975 |

This establishes that adding correctly mapped, compatible external training
data can substantially improve performance on the held-out split from that
external source. The C2 per-class `Y` mAP50-95 is **0.980**, confirming that
the C1 `Y`-to-`X` mapping failure was corrected.

This is **not** a claim of fully independent real-world generalisation. The
source lacks signer metadata and its dHash audit produced 422,239
near-duplicate candidates; C2's test is exact-hash-disjoint, not proven
near-duplicate- or signer-disjoint.

### Inference-speed evidence

During T4 GPU validation, the observed C1 pipeline timing was approximately
0.7 ms preprocessing, 2.4 ms model inference, and 1.3 ms postprocessing per
image. This is a model-evaluation timing measurement, not a complete webcam or
cloud end-to-end latency claim. A separate local benchmark script is included
for the final selected checkpoint.

## 8. Error analysis and robustness status

The project records concrete error evidence rather than relying only on a
single overall metric:

- A1 fails broadly under external domain shift.
- C1 maps every external Y image to X because of a verified training-label
  mapping defect.
- Exact test overlap was removed before corrected external scoring.
- Near-duplicate candidates and missing signer metadata remain unresolved
  robustness limitations.
- A2 shows that background removal is not automatically robust: it reduced
  internal validation performance.
- A3 shows that an oracle crop can overstate deployable performance.

The final robustness pack includes C2's clean external metrics and saved
evaluation plots. The remaining work is confidence-threshold calibration,
representative success/failure review, and a webcam/cloud latency benchmark.
No result is described as proof of general NSL translation.

## 9. Working prototype and cloud readiness

### Local webcam prototype

`realtime_sign_to_speech.py` accepts a YOLO checkpoint, opens a webcam, draws
detections, applies the confidence and stability gates, and optionally speaks
the accepted label. The code is ready; on macOS the user must grant the terminal
application Camera permission under **System Settings -> Privacy & Security ->
Camera**.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-demo.txt
python3 realtime_sign_to_speech.py --weights /path/to/final_best.pt --mute
```

Remove `--mute` only when speech is wanted. Press `q` to end the demo.

### Live browser deployment

The corrected C2 model is deployed as a public Hugging Face Space:
[**NSL Sign Recognition Demo**](https://huggingface.co/spaces/Candace352/nsl-sign-to-speech-demo).

It accepts an uploaded image or a single webcam snapshot, returns the detected
isolated sign with a confidence value and annotated bounding box, and is hosted
on Hugging Face ZeroGPU. The demo deliberately does **not** auto-speak a
prediction: its purpose is to make the recognition result and confidence
visible during technical evaluation. Camera access is requested by the browser
only when the user chooses **Capture from camera**.

The Space now loads the verified C2 checkpoint. Its model card and this README
retain the exact-hash-only and missing-signer-metadata limitations above.

### Local browser and container deployment

`deployment/app.py` provides a Gradio image/camera-frame interface, and
`deployment/Dockerfile` packages the service for a container platform.

```bash
python3 -m pip install -r deployment/requirements.txt
python3 deployment/app.py

docker build -t nsl-sign-to-speech -f deployment/Dockerfile .
docker run -p 7860:7860 nsl-sign-to-speech
```

The repository includes both a public browser demo and a portable container
configuration. It also includes a Render Blueprint (`render.yaml`) that
deploys the same C2 container on a CPU web service. See
[deployment/RENDER.md](deployment/RENDER.md) for the exact Render settings.
The free Render service sleeps while idle, so its first request may take about
a minute to wake. Remaining deployment work is to benchmark a representative
end-to-end request/response with C2 and calibrate the operating threshold.

## 10. Reproduce the pipeline

### Audit external split integrity

```bash
python scripts/audit_split_integrity.py \
  --split train=/path/to/external/images/train \
  --split val=/path/to/external/images/val \
  --split test=/path/to/external/images/test \
  --out results/external_split_audit
```

### Build corrected C2 data

```bash
python scripts/prepare_c2_corrected_dataset.py \
  --original /path/to/dev_full \
  --external /path/to/external/split_dataset \
  --source-data /path/to/external/dataset.yaml \
  --reference-data /path/to/dev_full/data.yaml \
  --out results/c2_corrected_data
```

### Evaluate a completed C2 checkpoint

```bash
python scripts/evaluate_models.py \
  --model C2=/path/to/C2_corrected/weights/best.pt \
  --data results/c2_corrected_data/external_clean_test/data.yaml \
  --out results/c2_clean_external_eval \
  --device auto
```

## 11. Repository guide

| Location | Contents |
|---|---|
| `scripts/` | Integrity audit, dataset preparation, evaluation, calibration, and latency tools |
| `realtime_sign_to_speech.py` | Webcam, reliability gating, and speech prototype |
| `deployment/` | Gradio app and Dockerfile |
| `RESULTS.md` | Detailed results and interpretation |
| `docs/EXPERIMENT_LOG.md` | Decision log and evidence trail |
| `PROJECT_FINISH_CHECKLIST.md` | Remaining technical work |
| `docs/PHASE2_DIAGNOSTICS_LEGACY.md` | Preserved detailed EDA and visual diagnostics |

Raw datasets, derived splits, Kaggle caches, trained weights, and secrets are
excluded from Git. This keeps the repository reproducible without publishing
private data or credentials.

## 12. Technical evaluation readiness

The repository directly supports the evaluation criteria through data audit
scripts, split controls, baseline/ablation comparison, metrics, error analysis,
fixed training seed, runnable prototype code, container configuration, and a
clear record of unresolved limits. Before the evaluation session, the remaining
items are: calibrate the confidence threshold on validation data, benchmark
the C2 checkpoint, verify the local camera demo, and measure final endpoint
latency.

## References

1. Kolawole, S., Osakuade, O., Saxena, N., & Olorisade, B. K. (2021).
   *Sign-to-Speech Model for Sign Language Understanding: A Case Study of
   Nigerian Sign Language.* [arXiv:2111.00995](https://arxiv.org/abs/2111.00995)
2. [Nigerian Sign Language Dataset — Lanfrica / Hugging Face](https://huggingface.co/datasets/Lanfrica/sign-to-speech-for-sign-language-understanding-a-case-study-of-nigerian-sign-language)
3. [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/)
