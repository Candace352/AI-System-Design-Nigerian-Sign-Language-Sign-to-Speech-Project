"""Export the C2 checkpoint to ONNX for the CPU browser demo.

Usage:
    python scripts/export_c2_onnx.py

Writes models/C2_best.onnx (static 416x416 input, opset 17). The weights are
unchanged; only the runtime format differs. Re-run after replacing C2_best.pt.
"""

from pathlib import Path
import shutil

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
checkpoint = ROOT / "models" / "C2_best.pt"
exported = Path(YOLO(str(checkpoint)).export(format="onnx", imgsz=416, dynamic=False, simplify=True, opset=17))
target = ROOT / "models" / "C2_best.onnx"
if exported.resolve() != target.resolve():
    shutil.move(str(exported), target)
print(f"Wrote {target}")
