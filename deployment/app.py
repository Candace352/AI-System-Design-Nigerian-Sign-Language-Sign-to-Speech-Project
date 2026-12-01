"""Browser-based C2 NSL sign recognizer for CPU cloud deployment."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import gradio as gr
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "C2_best.pt"
if not WEIGHTS.is_file():
    raise FileNotFoundError(f"Missing deployment model: {WEIGHTS}")
MODEL = YOLO(str(WEIGHTS))


def predict(image, confidence: float):
    if image is None:
        return None, "Please capture or upload an image."
    result = MODEL(image, conf=confidence, imgsz=640, verbose=False)[0]
    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
    if result.boxes is None or len(result.boxes) == 0:
        return annotated, "No supported isolated sign detected above the confidence threshold."
    index = int(result.boxes.conf.argmax().item())
    label = result.names[int(result.boxes.cls[index].item())].replace("_", " ")
    score = float(result.boxes.conf[index].item())
    return annotated, f"Prediction: {label} ({score:.1%} confidence)"


demo = gr.Interface(
    fn=predict,
    inputs=[gr.Image(type="numpy", label="Camera frame or image"), gr.Slider(0.1, 0.95, value=0.65, step=0.05, label="Confidence threshold")],
    outputs=[gr.Image(label="Detection"), gr.Textbox(label="Result")],
    title="Nigerian Sign Language - C2 Sign Recognition",
    description="Prototype for supported isolated signs. This is not a sentence-level translator.",
)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True,
    )
