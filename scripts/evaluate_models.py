"""Evaluate one or more YOLO checkpoints and save a compact JSON summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_model(value: str) -> tuple[str, Path]:
    try:
        name, path = value.split("=", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use NAME=/path/to/weights.pt") from exc
    weights = Path(path).expanduser().resolve()
    if not weights.is_file():
        raise argparse.ArgumentTypeError(f"Weights not found: {weights}")
    return name, weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", type=parse_model, required=True, help="NAME=/path/to/weights.pt")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto", help="auto, cpu, or CUDA device such as 0")
    args = parser.parse_args()
    data = args.data.expanduser().resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Data YAML not found: {data}")
    device = "0" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"data": str(data), "device": device, "models": {}}
    for name, weights in args.model:
        results = YOLO(str(weights)).val(
            data=str(data), split="test", imgsz=args.imgsz, batch=args.batch, device=device,
            project=str(out), name=name, exist_ok=True, plots=True,
        )
        summary["models"][name] = {
            "weights": str(weights), "precision": float(results.box.mp), "recall": float(results.box.mr),
            "map50": float(results.box.map50), "map50_95": float(results.box.map),
        }
    (out / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
