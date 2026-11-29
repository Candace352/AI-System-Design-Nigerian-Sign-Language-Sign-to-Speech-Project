"""Select the inference confidence threshold from validation data only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    results = YOLO(args.weights).val(
        data=args.data, split="val", imgsz=args.imgsz, device=args.device, plots=True
    )
    f1_curve = next(curve for curve in results.curves_results if curve[2:] == ["Confidence", "F1"])
    confidence, f1 = np.asarray(f1_curve[0]), np.asarray(f1_curve[1])
    mean_f1 = f1.mean(axis=0) if f1.ndim == 2 else f1
    best_index = int(mean_f1.argmax())
    report = {
        "selected_confidence": float(confidence[best_index]),
        "validation_macro_f1": float(mean_f1[best_index]),
        "selection_rule": "maximum macro F1 on validation data only",
        "test_data_used_for_selection": False,
    }
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "confidence_calibration.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
