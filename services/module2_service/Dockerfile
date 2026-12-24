FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic pydantic-settings PyJWT argon2-cffi torch scikit-learn
COPY services/ ./services/
COPY ml/ ./ml/
ENV PYTHONPATH=/app
EXPOSE 8003
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8003/health')"
CMD ["uvicorn", "services.module2_service.main:app", "--host", "0.0.0.0", "--port", "8003"]
