# Technical Evaluation Preparation — NSL Sign-to-Speech

## What this project is

This is a **multi-class object-detection project for supported, isolated Nigerian Sign Language (NSL) signs**. Given one camera frame or uploaded image, the YOLO26 model predicts a sign class, bounding box, and confidence. A local webcam prototype adds a confidence gate, temporal stability rule, cooldown, and optional speech output.

It is **not** continuous-sign recognition, full NSL translation, sentence generation, or a claim of universal real-world generalisation.

The final deployment model is **C2**, a corrected compatible-data adaptation of A1. C1 is retained only as error-analysis evidence because a label-mapping defect trained external `Y` examples as `X`.

---

## How the generic grid maps to this vision project

| Generic evaluation theme | NSL project-specific evidence | Current status |
|---|---|---|
| Data hygiene, features, and collinearity | Image/label pairing, annotation coverage, class frequency, box geometry, image resolution, exact-hash duplicate audit, and dHash candidate screening | Evidence available |
| Leakage-free split | Separate train/validation/test directories; exact hashes checked across external splits; no preprocessing fit on validation/test; generated exact-hash-clean external test | Evidence available, with stated limitations |
| Modeling and evaluation | A1 full-image baseline; A2 background-removal ablation; A3 oracle-crop diagnostic; external A1 shift test; C1 defect analysis; corrected C2 | Evidence available |
| Error analysis and robustness | Domain-shift result, A2/A3 ablations, C1 `Y -> X` failure, exact-overlap removal, missing signer metadata and unreviewed near-duplicate candidates | Evidence available; limitations remain open |
| Reproducibility and cloud deployment | Public GitHub README, scripts, fixed file paths/arguments, Dockerfile, Render Blueprint, live Render application | Evidence available; record latency before evaluation |

The rubric's generic items such as MCAR/MAR/MNAR tests, imputation, VIF, and tabular-feature collinearity do not apply to raw image detection. Do **not** dismiss them casually. Explain that their project-appropriate equivalents are annotation quality, box/image diagnostics, duplicate and split analysis, class distribution, and train-only augmentation.

---

## The evidence to have open during evaluation

1. **Repository and README**  
   <https://github.com/Candace352/AI-System-Design-Nigerian-Sign-Language-Sign-to-Speech-Project>

2. **Live deployment**  
   <https://nsl-sign-to-speech.onrender.com>

3. **Primary project files**
   - `README.md` — project narrative, experiment decisions, metrics, and limitations.
   - `scripts/audit_split_integrity.py` — hash-based split audit.
   - `scripts/prepare_exact_clean_external_test.py` — produces the exact-hash-clean external test.
   - `scripts/prepare_c2_corrected_dataset.py` — reads the external YAML rather than manually rebuilding class IDs.
   - `scripts/evaluate_models.py` — repeatable evaluation.
   - `scripts/calibrate_confidence_threshold.py` — validation-only threshold-selection procedure.
   - `scripts/benchmark_inference.py` — latency/FPS procedure.
   - `deployment/Dockerfile`, `render.yaml`, and `deployment/app.py` — cloud deployment.
   - `realtime_sign_to_speech.py` — local webcam + speech reliability layer.

---

## Exact results to know

### Internal preprocessing comparison

| Run | Representation | Precision | Recall | mAP50 | mAP50-95 | Interpretation |
|---|---|---:|---:|---:|---:|---|
| A1 | Full image | 0.841 | 0.815 | 0.873 | 0.568 | Chosen deployable internal baseline |
| A2 | Background removed | 0.792 | 0.711 | 0.794 | 0.514 | Rejected: removing background hurt performance |
| A3 | Ground-truth sign-region crop | 0.883 | 0.741 | 0.866 | 0.784 | Oracle diagnostic only; a live webcam has no ground-truth crop |

### External, exact-hash-clean comparison

The external supplied split had 23,507 train images, 5,037 validation images, and 5,038 test images. The audit found **17 exact cross-split pairs**. Removing the **9 test images** that exactly matched train or validation produced a **3,480-image, 23-class shared-letter external test**.

| Model | Precision | Recall | mAP50 | mAP50-95 | Correct interpretation |
|---|---:|---:|---:|---:|---|
| A1 full image | 0.475 | 0.315 | 0.291 | 0.145 | Large external domain shift |
| C1 | 0.999 | 0.957 | 0.957 | 0.934 | Invalid final result: all 154 true `Y` images predicted as `X` due to mapping defect |
| C2 corrected adaptation | 0.999 | 1.000 | 1.000 | 0.975 | Correct compatible-data result on the exact-hash-clean split |

### Critical limitation to say with C2

The C2 result proves strong performance on an **exact-hash-disjoint** held-out partition from the compatible external source. It does **not** prove signer-disjoint or near-duplicate-disjoint real-world generalisation. The source has no signer metadata, and dHash screening produced **422,239 near-duplicate candidates** at distance <= 5; candidates were not all manually confirmed or purged.

---

## Likely technical questions and concise answers

### 1. What is the unit of prediction and what is the cost of error?

The unit is one image or webcam frame containing an isolated sign. The model returns a class, a bounding box, and confidence. A wrong prediction can create misleading speech, so the webcam design requires a confidence gate, eight consecutive matching frames, and a two-second cooldown before speech.

### 2. Why use object detection rather than simple image classification?

The source annotations already provide labelled bounding boxes. Detection preserves the signing-region location, gives a visible box for inspection, and is useful when the signer is not perfectly centred. The task still assumes one supported isolated sign per frame.

### 3. How did you prevent leakage?

I used fixed train, validation, and test partitions. YOLO augmentation is training-only. For the external dataset I ran SHA-256 exact-hash checks across the supplied splits, found 17 cross-split exact pairs, and removed the nine contaminated test images before the final external evaluation. No test images were used to select the model or preprocessing representation.

### 4. Does your split prove fully independent generalisation?

No. The external test is exact-hash-clean, which is stronger than using the supplied split unchanged, but the source has no signer IDs and dHash produced many near-duplicate candidates. I explicitly describe C2 as exact-hash-disjoint evidence, not proof of signer-independent real-world performance.

### 5. Why did you select A1 over A2 and A3?

Background removal in A2 reduced mAP50-95 from 0.568 to 0.514, so it did not help. A3's crop had strong mAP50-95, but it uses ground-truth boxes to crop the image. Those boxes do not exist before prediction in a real webcam stream, so A3 is an oracle diagnostic, not an honest deployment path. A1 full images are the strongest deployable baseline.

### 6. Why is C1 not the final model despite strong numbers?

C1 manually recreated a source label order incorrectly. The public source YAML has 32 classes and no `x`; raw class ID 31 is `y`. C1 instead labelled external `Y` training examples as X. On the exact-clean test, all 154 true Y examples were predicted as X. I kept that finding as error analysis and corrected it in C2 by reading the source YAML directly.

### 7. What does C2's 1.000 mAP50 mean?

It means C2 performed extremely well on the generated exact-hash-clean external partition after training with correctly mapped compatible external training data. It is not a claim that the model will perform perfectly on unseen signers, cameras, or continuous NSL conversations. The remaining duplicate and signer limitations are material.

### 8. How is the confidence threshold selected?

The deployed browser demo exposes a conservative 0.65 operating default. It is a provisional safety choice, not a tuned test-set result. The reproducible selection method is `scripts/calibrate_confidence_threshold.py`: maximise macro F1 on the validation partition only, record the selected value, then freeze it before the final test evaluation. Complete and save this calibration before the evaluation session.

### 9. What is deployed and how can it be reproduced?

The C2 image/camera-frame demo is deployed as a Docker web service on Render. `render.yaml` describes the Free CPU service; `deployment/Dockerfile` packages the app and C2 weights. The public repository contains the exact deployment files and no API keys. The free instance may sleep while idle, which creates a cold-start delay.

### 10. What is your latency claim?

The only recorded timing is a T4 GPU validation measurement of approximately 0.7 ms preprocessing, 2.4 ms inference, and 1.3 ms postprocessing per image. That is not end-to-end webcam or cloud latency. Before evaluation, run `scripts/benchmark_inference.py` with C2 and report device, image size, warm-up, sample count, p50, p95, mean latency, and FPS.

---

## Remaining pre-evaluation tasks — in order

1. **Calibrate the operating threshold on validation only.** Save the generated `confidence_calibration.json`, put the chosen value into the demo/webcam command, and do not re-select it on the test set.
2. **Run and save the C2 latency benchmark.** Distinguish model-call latency from webcam, text-to-speech, and Render cold-start latency.
3. **Perform a short prototype smoke test.** Use one supported sign and one unsupported/low-confidence scenario. Verify that the browser deployment returns a detection or safely reports no detection.
4. **Run the local webcam script with C2.** Use `--mute` first; then demonstrate speech only after confirming macOS Camera permission. The script's default checkpoint is C2.
5. **Prepare a compact evidence folder.** Keep the split-audit JSON/CSV, clean-test manifest/report, C2 metric JSON and plots, calibration JSON, latency JSON, one representative A1 failure, and C1 Y-error evidence.
6. **Rehearse the ten answers above.** State results with their limitations; never substitute C1 for C2 or imply that exact-hash-clean means signer-disjoint.

---

## Demonstration order

1. Open the GitHub README and state the scope: isolated signs, not full translation.
2. Show the preprocessing decision table (A1, A2, A3).
3. Show the external audit and explain 17 exact pairs / 9 removed test images.
4. Show A1's external performance drop as the domain-shift finding.
5. Explain the C1 Y-to-X mapping error, then show C2 as the corrected result.
6. Open the Render demo. On the Free tier, wake it up approximately one minute before it is needed.
7. State the honest limitations before questions: no signer metadata; near-duplicate candidates not fully resolved; browser demo handles isolated signs only.

This order makes the project look rigorous because it foregrounds audit evidence and correction, rather than presenting the strongest metric without its context.
