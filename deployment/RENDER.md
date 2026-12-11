# Deploying the C2 browser demo on Render

This deployment is a public CPU-based Gradio interface for the corrected C2
checkpoint. It is designed for demonstration and evaluation, not for a
production sign-language service.

## Free-instance settings

The free Render instance is CPU-only with 512 MB of RAM. The original PyTorch
runtime used roughly 600 MB before any image arrived (PyTorch import ~230 MB,
first inference ~185 MB), and a full-size phone photo added another ~300 MB, so
Render restarted the service with an out-of-memory error.

The demo therefore serves the same C2 weights exported to ONNX
(`models/C2_best.onnx`, 640x640 input) through `onnxruntime`, with no PyTorch or
Ultralytics in the container. Pre- and post-processing reproduce Ultralytics'
letterbox and top-1 detection; on a parity check the ONNX app matched the `.pt`
checkpoint on 27/27 images (same label, confidence equal to 4 decimals, boxes
within ~2 px).

Uploads are decoded directly at reduced size (longest side 960 px, JPEG draft
decoding), so a 12 MP photo never exists in memory at full resolution.

The following historical local measurement was made with the earlier 416 × 416
ONNX export (6 requests including five 4032x3024 photos). The 640 × 640 export
must be benchmarked separately before making a latency or memory claim:

| Runtime | Peak RSS | Time per large photo |
|---|---|---|
| PyTorch + Ultralytics (previous) | ~970 MB | ~2.0 s |
| ONNX Runtime (earlier 416 × 416 export) | ~285 MB | ~0.5 s |

The free instance may still sleep while idle and take roughly a minute to wake.
For a reliability-critical or concurrent public service, use a larger paid
instance and benchmark the chosen configuration separately.

## What is deployed

- `deployment/app.py` loads `models/C2_best.onnx`.
- `scripts/export_c2_onnx.py` regenerates it from `models/C2_best.pt`; re-run it
  whenever the checkpoint changes.
- Wide camera frames are centre-cropped to 4:3 before inference, matching the
  aspect ratio of the 640 × 480 training images more closely.
- `deployment/Dockerfile` installs the fixed Python dependencies and launches
  the Gradio server.
- Render provides a `PORT`; the app binds to it automatically.
- No API key, webcam recording, uploaded image, or prediction is written to
  disk by the application.

## Render configuration

Create a **Web Service** from the GitHub repository with:

| Setting | Value |
|---|---|
| Runtime | Docker |
| Branch | `main` |
| Build context | Repository root |
| Instance type | Free |
| Health check | `/` |

Do not add secrets: this demo has none. After deployment, use the generated
public URL. On Render's free plan, an idle service may take about a minute to
wake before the first request.

## Quick acceptance check

1. Open the Render URL in a private browser window.
2. Upload one known NSL image.
3. Confirm that an annotated image and label appear.
4. Refresh the page and repeat with the confidence threshold at 0.65.

The browser demo intentionally does not speak a label automatically. The
separate local webcam prototype uses a temporal stability gate before speech.
