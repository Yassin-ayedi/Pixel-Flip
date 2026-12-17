# Image shared by the producer and the signing station (eo-ground).
# Build context: the repository root (see compose.yaml).
FROM python:3.12-slim
# Generous timeout and retries: downloads go through the VM's NAT and can be slow.
RUN pip install --no-cache-dir --timeout 120 --retries 10 cryptography pillow numpy
WORKDIR /app
COPY src/ src/
COPY lab/services/ground/producer.py lab/services/ground/signer.py lab/services/ground/feed_images.txt lab/services/ground/
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app
