"""Shared configuration loaded from environment variables."""
from functools import lru_cache
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "backend/.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    # Security & JWT
    JWT_SECRET_KEY: str = "voicemate-dev-secret-key-9f4c2b8e1a7d3f60c5e2b9a4d8f1c3e7"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = 120
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000,http://localhost:80,http://127.0.0.1:80"

    # Seed accounts
    SEED_DEMO_USERS: bool = True
    DEMO_STUDENT_EMAIL: str = "student@voicemate.ai"
    DEMO_STUDENT_PASSWORD: str = "Student@123!"
    DEMO_MENTOR_EMAIL: str = "mentor@voicemate.ai"
    DEMO_MENTOR_PASSWORD: str = "Mentor@123!"
    DEMO_ADMIN_EMAIL: str = "admin@voicemate.ai"
    DEMO_ADMIN_PASSWORD: str = "Admin@123!"

    # Databases
    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGODB_DATABASE: str = "voicemate_ai"
    MONGODB_DB_NAME: str = "voicemate_ai"
    CHROMA_HOST: str = "localhost"
    CHROMA_PORT: int = 8009
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"

    # Service URLs
    AUTH_SERVICE_URL: str = "http://localhost:8001"
    MODULE1_SERVICE_URL: str = "http://localhost:8002"
    MODULE2_SERVICE_URL: str = "http://localhost:8003"
    MODULE3_SERVICE_URL: str = "http://localhost:8004"
    MODULE4_SERVICE_URL: str = "http://localhost:8005"

    # Module 1 & Search
    OPENAI_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    HF_TOKEN: str = ""
    FIRECRAWL_API_KEY: str = ""
    MODULE1_TEXT_MODEL: str = "google/flan-t5-base"
    MODULE1_ASR_MODEL: str = "openai/whisper-tiny"
    MODULE1_VISION_MODEL: str = "Salesforce/blip-image-captioning-base"

    # Module 3
    RAG_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RAG_GENERATION_MODEL: str = "google/flan-t5-base"
    RAG_CHUNK_SIZE: int = 500
    RAG_CHUNK_OVERLAP: int = 80
    RAG_TOP_K: int = 5
    RAG_SIMILARITY_THRESHOLD: float = 0.25

    # Module 4
    OFFLINE_MODEL_ID: str = "Qwen/Qwen2.5-0.5B-Instruct"
    OFFLINE_MODEL_LOCAL_DIR: str = "./data/models/qwen2.5-0.5b-instruct"
    OFFLINE_ADAPTER_DIR: str = "./data/models/qwen2.5-0.5b-voicemate-lora"
    OPENFRONTIER_ADAPTER_DIR: str = "./checkpoints/openfrontier/best_adapter"

    # Uploads
    MAX_UPLOAD_SIZE_MB: int = 50

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
