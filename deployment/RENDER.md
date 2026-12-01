# Deploying the C2 browser demo on Render

This deployment is a public CPU-based Gradio interface for the corrected C2
checkpoint. It is designed for demonstration and evaluation, not for a
production sign-language service.

## What is deployed

- `deployment/app.py` loads `models/C2_best.pt`.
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
