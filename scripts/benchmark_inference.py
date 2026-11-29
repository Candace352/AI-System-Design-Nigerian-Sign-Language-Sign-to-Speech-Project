"""Measure end-to-end image inference latency for a fixed model and image sample."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    image_paths = [path for path in sorted(args.images.iterdir()) if path.suffix.lower() in {".jpg", ".jpeg", ".png"}][: args.limit]
    if not image_paths:
        raise ValueError("No benchmark images found")
    model = YOLO(args.weights)
    model(str(image_paths[0]), imgsz=args.imgsz, device=args.device, verbose=False)  # warm-up
    durations = []
    for path in image_paths:
        started = time.perf_counter()
        model(str(path), imgsz=args.imgsz, device=args.device, verbose=False)
        durations.append((time.perf_counter() - started) * 1000)

    values = np.asarray(durations)
    report = {
        "device": args.device,
        "images": len(durations),
        "mean_latency_ms": float(values.mean()),
        "p50_latency_ms": float(np.percentile(values, 50)),
        "p95_latency_ms": float(np.percentile(values, 95)),
        "mean_fps": float(1000 / values.mean()),
        "note": "End-to-end single-image model-call timing; camera and text-to-speech time are excluded.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
