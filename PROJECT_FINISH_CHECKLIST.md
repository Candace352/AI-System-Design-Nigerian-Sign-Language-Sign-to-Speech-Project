# Project finish checklist

## 1. Integrity evidence - required before final claims

- [x] Run `scripts/audit_split_integrity.py` on the external train, validation, and test image folders.
- [x] Record the finding: 17 exact cross-split pairs; signer independence cannot be confirmed without metadata.
- [x] Run `scripts/prepare_exact_clean_external_test.py`; it removed 9 exact-overlap test images.
- [x] Run `scripts/evaluate_models.py` for A1 and C1 on the corrected 23-letter clean test; discovered C1 maps every external Y image to X.
- [x] Build and train corrected C2 using the source YAML's real 32-class mapping; do not use C1 as the final model.
- [x] Evaluate C2 on the exact-hash-clean 3,480-image external test: precision 0.999, recall 1.000, mAP50 1.000, mAP50-95 0.975.
- [ ] Keep the audit report, duplicate CSVs, clean-test report and clean metrics JSON in a committed `results/` evidence folder.

## 2. Operational threshold and error evidence

- [ ] Run `scripts/calibrate_confidence_threshold.py` on the validation split only.
- [x] Keep the conservative 0.65 prototype default as a command-line argument; replace it with the validation-selected value after calibration.
- [ ] Retain confusion matrices, PR/F1 curves, and representative external-A1 failure examples.
- [x] Diagnose C1's Y failure: all 154 Y images predict X because source label ID 31 was incorrectly mapped as X in C1 training.
- [ ] Run `scripts/benchmark_inference.py` locally and record latency/FPS.

## 3. Prototype demonstration

- [ ] Enable Terminal camera permission on macOS.
- [ ] Run `python3 realtime_sign_to_speech.py --mute` and verify the live box/label overlay.
- [ ] Run without `--mute` and verify confidence filtering, eight-frame stability, and cooldown speech behavior.

## 4. Reproducibility and deployment

- [x] Commit this project to an accessible GitHub repository.
- [ ] Confirm `README.md` works from a clean environment.
- [x] Publish the C2 Gradio app from `deployment/` on Render: https://nsl-sign-to-speech.onrender.com
- [ ] Do not commit private/raw data or API credentials.
