FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_NUM_THREADS=1 \
    INFERENCE_IMAGE_SIZE=416

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY deployment/requirements.txt /app/requirements.txt
# Render has no GPU. Install CPU-only PyTorch before Ultralytics so pip does not
# resolve the substantially larger CUDA-enabled dependency stack.
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1 \
    && python -m pip install -r requirements.txt
COPY deployment/app.py /app/deployment/app.py
COPY models/C2_best.pt /app/models/C2_best.pt
EXPOSE 7860
CMD ["python", "deployment/app.py"]
