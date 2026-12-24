FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic pydantic-settings PyJWT argon2-cffi python-multipart pypdf python-docx chromadb sentence-transformers torch transformers
COPY services/ ./services/
ENV PYTHONPATH=/app
EXPOSE 8004
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8004/health')"
CMD ["uvicorn", "services.module3_service.main:app", "--host", "0.0.0.0", "--port", "8004"]
