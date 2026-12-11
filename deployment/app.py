"""Browser-based C2 NSL sign recognizer for CPU cloud deployment.

The public demo runs on a Render Free instance (512 MB RAM, shared CPU). Importing
PyTorch alone costs ~230 MB and its first inference another ~185 MB, which left no
headroom for a phone photo and caused out-of-memory restarts. This app therefore
serves the same trained C2 checkpoint exported to ONNX (``models/C2_best.onnx``,
produced by ``scripts/export_c2_onnx.py``) through onnxruntime, with no PyTorch or
Ultralytics at runtime. Pre- and post-processing mirror Ultralytics' detect
pipeline (letterbox with grey padding, BGR->RGB, /255, top-1 detection), and the
export was checked for prediction parity against the .pt checkpoint.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "C2_best.onnx"
if not WEIGHTS.is_file():
    raise FileNotFoundError(f"Missing deployment model: {WEIGHTS}")

# Longest side an upload is decoded to. The model receives a 640-pixel
# letterboxed image, so larger inputs add memory without adding detail.
MAX_INPUT_SIDE = int(os.getenv("MAX_INPUT_SIDE", "960"))
# Refuse absurd uploads (decompression bombs) before decoding them.
Image.MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "60000000"))

_options = ort.SessionOptions()
_options.intra_op_num_threads = int(os.getenv("ORT_NUM_THREADS", "1"))
_options.inter_op_num_threads = 1
_options.enable_cpu_mem_arena = False  # return memory between requests
_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
SESSION = ort.InferenceSession(str(WEIGHTS), _options, providers=["CPUExecutionProvider"])
INPUT = SESSION.get_inputs()[0]
INPUT_NAME = INPUT.name
INPUT_SIZE = int(INPUT.shape[2])  # static export, e.g. 640

# Ultralytics stores class names in the ONNX metadata as a Python dict literal.
_names_raw = SESSION.get_modelmeta().custom_metadata_map.get("names", "{}")
try:
    NAMES = {int(k): v for k, v in json.loads(_names_raw.replace("'", '"')).items()}
except json.JSONDecodeError:
    import ast

    NAMES = {int(k): v for k, v in ast.literal_eval(_names_raw).items()}


def _load_rgb(path: str) -> np.ndarray:
    """Decode an upload straight to a small RGB array.

    Gradio passes the file path untouched (type="filepath", no image_mode), so
    the full-resolution photo is never materialised. For JPEGs, draft() asks the
    decoder for a 1/2, 1/4 or 1/8 scale image directly.
    """
    with Image.open(path) as im:
        im.draft("RGB", (MAX_INPUT_SIDE, MAX_INPUT_SIDE))
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        im.thumbnail((MAX_INPUT_SIDE, MAX_INPUT_SIDE), Image.Resampling.LANCZOS)
        return np.asarray(im).copy()


def _centre_crop_wide_frame(rgb: np.ndarray) -> np.ndarray:
    """Crop a wide camera image to the 4:3 aspect ratio used in training.

    The source images are 640 x 480. Browser cameras commonly produce 16:9
    frames; retaining that extra width makes the signing hand much smaller
    before the model's square letterbox resize.
    """
    height, width = rgb.shape[:2]
    if width / height <= 4 / 3:
        return rgb
    crop_width = int(height * 4 / 3)
    left = (width - crop_width) // 2
    return rgb[:, left : left + crop_width]


def _letterbox(rgb: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Resize with unchanged aspect ratio and pad to INPUT_SIZE (Ultralytics style)."""
    h, w = rgb.shape[:2]
    gain = min(INPUT_SIZE / h, INPUT_SIZE / w)
    new_w, new_h = round(w * gain), round(h * gain)
    pad_w, pad_h = (INPUT_SIZE - new_w) / 2, (INPUT_SIZE - new_h) / 2
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (new_w, new_h) != (w, h) else rgb
    top, bottom = round(pad_h - 0.1), round(pad_h + 0.1)
    left, right = round(pad_w - 0.1), round(pad_w + 0.1)
    boxed = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return boxed, gain, left, top


def detect(rgb: np.ndarray, confidence: float):
    """Return (label, score, (x1, y1, x2, y2)) for the top detection, or None."""
    boxed, gain, pad_x, pad_y = _letterbox(rgb)
    blob = np.ascontiguousarray(boxed.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    output = SESSION.run(None, {INPUT_NAME: blob})[0][0]  # (4 + classes, candidates)
    scores = output[4:]
    best_class_per_box = scores.argmax(axis=0)
    best_score_per_box = scores[best_class_per_box, np.arange(scores.shape[1])]
    best = int(best_score_per_box.argmax())
    score = float(best_score_per_box[best])
    if score < confidence:
        return None
    cx, cy, bw, bh = output[:4, best]
    x1 = (cx - bw / 2 - pad_x) / gain
    y1 = (cy - bh / 2 - pad_y) / gain
    x2 = (cx + bw / 2 - pad_x) / gain
    y2 = (cy + bh / 2 - pad_y) / gain
    h, w = rgb.shape[:2]
    box = (
        int(np.clip(x1, 0, w)), int(np.clip(y1, 0, h)),
        int(np.clip(x2, 0, w)), int(np.clip(y2, 0, h)),
    )
    return NAMES.get(int(best_class_per_box[best]), str(best_class_per_box[best])), score, box


def _annotate(rgb: np.ndarray, label: str, score: float, box) -> np.ndarray:
    out = rgb.copy()
    x1, y1, x2, y2 = box
    colour = (255, 56, 56)
    thickness = max(2, round(sum(out.shape[:2]) / 600))
    cv2.rectangle(out, (x1, y1), (x2, y2), colour, thickness)
    text = f"{label} {score:.2f}"
    font_scale = thickness / 3
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
    top = y1 - th - 6 if y1 - th - 6 >= 0 else y1
    cv2.rectangle(out, (x1, top), (x1 + tw + 4, top + th + 6), colour, -1)
    cv2.putText(out, text, (x1 + 2, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA)
    return out


def predict(image_path, confidence: float):
    if image_path is None:
        return None, "Please capture or upload an image."
    try:
        rgb = _load_rgb(image_path)
    except Image.DecompressionBombError:
        return None, "Image is too large. Please upload a photo under 60 megapixels."
    except Exception:
        return None, "Could not read that image. Please upload a JPG, PNG or WEBP photo."
    rgb = _centre_crop_wide_frame(rgb)
    found = detect(rgb, float(confidence))
    if found is None:
        message = "No supported isolated sign detected above the confidence threshold."
        annotated = rgb
    else:
        label, score, box = found
        annotated = _annotate(rgb, label, score, box)
        message = f"Prediction: {label.replace('_', ' ')} ({score:.1%} confidence)"
    gc.collect()
    return annotated, message


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="filepath", label="Camera frame or image", mirror_webcam=False),
        gr.Slider(0.1, 0.95, value=0.65, step=0.05, label="Confidence threshold"),
    ],
    outputs=[gr.Image(label="Detection", format="jpeg"), gr.Textbox(label="Result")],
    flagging_mode="never",
    title="Nigerian Sign Language - C2 Sign Recognition",
    description="Prototype for supported isolated signs. This is not a sentence-level translator.",
)
# Process one request at a time on the small free CPU instance.
demo = demo.queue(default_concurrency_limit=1, max_size=8)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True,
    )
