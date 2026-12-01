FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ORT_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MAX_INPUT_SIDE=960 \
    MALLOC_ARENA_MAX=2 \
    GRADIO_ANALYTICS_ENABLED=False

# The demo runs the C2 checkpoint through onnxruntime (CPU) instead of PyTorch,
# which keeps the Render Free instance well under its 512 MB memory limit.
COPY deployment/requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt
COPY deployment/app.py /app/deployment/app.py
COPY models/C2_best.onnx /app/models/C2_best.onnx
EXPOSE 7860
CMD ["python", "deployment/app.py"]
