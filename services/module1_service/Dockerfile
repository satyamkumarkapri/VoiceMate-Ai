FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic pydantic-settings PyJWT argon2-cffi python-multipart numpy pillow opencv-python-headless imageio-ffmpeg rapidocr-onnxruntime torch transformers
COPY services/ ./services/
ENV PYTHONPATH=/app
EXPOSE 8002
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')"
CMD ["uvicorn", "services.module1_service.main:app", "--host", "0.0.0.0", "--port", "8002"]
