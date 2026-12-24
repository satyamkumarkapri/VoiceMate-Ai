FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic pydantic-settings pymongo motor PyJWT argon2-cffi torch transformers peft accelerate
COPY services/ ./services/
COPY ml/ ./ml/
ENV PYTHONPATH=/app
EXPOSE 8005
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8005/health')"
CMD ["uvicorn", "services.module4_service.main:app", "--host", "0.0.0.0", "--port", "8005"]
