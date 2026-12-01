FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY deployment/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY deployment/app.py /app/deployment/app.py
COPY models/C2_best.pt /app/models/C2_best.pt
EXPOSE 7860
CMD ["python", "deployment/app.py"]
