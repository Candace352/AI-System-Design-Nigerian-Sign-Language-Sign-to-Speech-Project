"""Browser-based C2 NSL sign recognizer for CPU cloud deployment."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import gradio as gr
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "C2_best.pt"
if not WEIGHTS.is_file():
    raise FileNotFoundError(f"Missing deployment model: {WEIGHTS}")

# The public Render service is CPU-only and memory constrained. One inference
# thread and a smaller deployment image size prevent concurrent requests from
# exhausting the Free instance while leaving the trained checkpoint unchanged.
torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "1")))
INFERENCE_IMAGE_SIZE = int(os.getenv("INFERENCE_IMAGE_SIZE", "416"))
MODEL = YOLO(str(WEIGHTS))


def predict(image, confidence: float):
    if image is None:
        return None, "Please capture or upload an image."
    # Gradio supplies RGB NumPy images. Ultralytics treats NumPy frames as
    # OpenCV-style BGR, so convert before inference; otherwise the channel swap
    # can materially change a sign prediction. result.plot() returns BGR and is
    # converted back to RGB below for browser display.
    bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result = MODEL(
        bgr_image,
        conf=float(confidence),
        imgsz=INFERENCE_IMAGE_SIZE,
        device="cpu",
        max_det=1,
        verbose=False,
    )[0]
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
# Process one request at a time. This is deliberate for the small free CPU
# instance; it avoids two simultaneous image requests doubling peak memory.
demo = demo.queue(default_concurrency_limit=1, max_size=1)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True,
    )
