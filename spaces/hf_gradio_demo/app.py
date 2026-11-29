"""Public Gradio demonstration for isolated NSL sign recognition.

Place the selected checkpoint at `model/best.pt`. The deployment deliberately
accepts a still image or a camera snapshot, rather than claiming continuous
sign-language translation.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO


WEIGHTS = Path("model/best.pt")
DEFAULT_CONFIDENCE = 0.65

if not WEIGHTS.is_file():
    raise FileNotFoundError(
        "Model file missing. Upload the selected checkpoint as model/best.pt. "
        "Do not upload raw datasets or credentials."
    )

MODEL = YOLO(str(WEIGHTS))


def predict(image: np.ndarray | None, confidence: float) -> tuple[np.ndarray | None, str]:
    """Validate a single frame and return an annotated prediction."""
    if image is None:
        return None, "No image received. Upload an image or capture a webcam frame."
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        return None, "Unsupported image format. Please provide a normal RGB image."
    if image.size == 0:
        return None, "The image is empty. Please try another image."

    result = MODEL(image, conf=float(confidence), imgsz=640, verbose=False)[0]
    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
    if result.boxes is None or len(result.boxes) == 0:
        return annotated, (
            "No supported isolated sign was detected above the selected threshold. "
            "Try clearer lighting, a single visible sign, or a different frame."
        )

    best = int(result.boxes.conf.argmax().item())
    label = result.names[int(result.boxes.cls[best].item())].replace("_", " ")
    score = float(result.boxes.conf[best].item())
    reliability = "accepted" if score >= confidence else "not accepted"
    return annotated, f"Prediction: {label} | confidence: {score:.1%} | output: {reliability}"


with gr.Blocks(title="NSL Sign-to-Speech Prototype") as demo:
    gr.Markdown(
        "# Nigerian Sign Language Sign Recognition\n"
        "Upload an image or capture one webcam frame. This research prototype "
        "supports trained **isolated signs** only; it is not a continuous or "
        "sentence-level translator."
    )
    with gr.Row():
        image = gr.Image(label="NSL image or camera frame", sources=["upload", "webcam"], type="numpy")
        annotated = gr.Image(label="Detection result")
    confidence = gr.Slider(0.10, 0.95, value=DEFAULT_CONFIDENCE, step=0.05, label="Confidence threshold")
    output = gr.Textbox(label="Prediction status")
    run = gr.Button("Recognise sign", variant="primary")
    run.click(predict, inputs=[image, confidence], outputs=[annotated, output], api_name="predict")
    gr.Markdown(
        "**Reliability note:** a model prediction is not spoken automatically in this "
        "browser demo. The local webcam prototype additionally requires eight stable "
        "consecutive frames before speech output."
    )


if __name__ == "__main__":
    demo.launch()
