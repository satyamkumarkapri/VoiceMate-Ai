"""Shared configuration loaded from environment variables (12-Factor App)."""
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
    CORS_ORIGINS: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:80,http://127.0.0.1:80"
    )
    ALLOW_SELF_ROLE_REGISTRATION: bool = False
    DEV_RETURN_RESET_TOKEN: bool = False
    PASSWORD_RESET_EXPIRE_MINUTES: int = 20

    # Seed accounts (only active when SEED_DEMO_USERS=true)
    SEED_DEMO_USERS: bool = True
    DEMO_STUDENT_EMAIL: str = "student@voicemate.ai"
    DEMO_STUDENT_PASSWORD: str = "Student@123!"
    DEMO_MENTOR_EMAIL: str = "mentor@voicemate.ai"
    DEMO_MENTOR_PASSWORD: str = "Mentor@123!"
    DEMO_ADMIN_EMAIL: str = "admin@voicemate.ai"
    DEMO_ADMIN_PASSWORD: str = "Admin@123!"

    # Primary System of Record (MongoDB) & Explicit Dev-Only Local SQLite Fallback
    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGODB_DATABASE: str = "voicemate_ai"
    MONGODB_DB_NAME: str = "voicemate_ai"
    DEV_LOCAL_STORE_FALLBACK: bool = True
    DEV_LOCAL_STORE_PATH: str = "./data/local_dev_store.sqlite3"

    # Vector Stores (explicit abstraction — never pretend backends are interchangeable)
    VECTOR_STORE_BACKEND: str = "auto"  # auto | chromadb | local_numpy | atlas | pgvector
    CHROMA_HOST: str = "localhost"
    CHROMA_PORT: int = 8009
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    ATLAS_VECTOR_SEARCH_ENABLED: bool = False
    ATLAS_VECTOR_INDEX_NAME: str = "voicemate_vector_index"
    SUPABASE_URL: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""
    SUPABASE_DB_URL: str = ""
    SUPABASE_VECTOR_TABLE: str = "voicemate_embeddings"

    # Service URLs
    AUTH_SERVICE_URL: str = "http://localhost:8001"
    MODULE1_SERVICE_URL: str = "http://localhost:8002"
    MODULE2_SERVICE_URL: str = "http://localhost:8003"
    MODULE3_SERVICE_URL: str = "http://localhost:8004"
    MODULE4_SERVICE_URL: str = "http://localhost:8005"

    # Module 1 & External Model/Search Providers
    OPENAI_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_DEFAULT_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_FAST_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_REASONING_MODEL: str = "gemini-2.5-pro"
    GEMINI_CODING_MODEL: str = "gemini-2.5-flash"
    GEMINI_MULTIMODAL_MODEL: str = "gemini-2.5-flash"
    GEMINI_LIGHTWEIGHT_MODEL: str = "gemini-2.5-flash-lite"
    NVIDIA_API_KEY: str = ""
    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NVIDIA_DEFAULT_MODEL: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    NVIDIA_REASONING_MODEL: str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    NVIDIA_CODING_MODEL: str = "qwen/qwen4-35b-a3b"
    GROQ_API_KEY: str = ""
    GROQ_DEFAULT_MODEL: str = "openai/gpt-oss-20b"
    GROQ_REASONING_MODEL: str = "openai/gpt-oss-120b"
    GROQ_CODING_MODEL: str = "qwen/qwen3.8-27b"
    CLOUDFLARE_ACCOUNT_ID: str = ""
    CLOUDFLARE_API_TOKEN: str = ""
    CLOUDFLARE_DEFAULT_MODEL: str = "@cf/meta/llama-3.1-8b-instruct"
    CLOUDFLARE_AI_GATEWAY_ENABLED: bool = False
    CLOUDFLARE_AI_GATEWAY_BASE_URL: str = ""
    HF_TOKEN: str = ""
    FIRECRAWL_API_KEY: str = ""
    MODULE1_TEXT_MODEL: str = "google/flan-t5-base"
    MODULE1_ASR_MODEL: str = "openai/whisper-tiny"
    MODULE1_VISION_MODEL: str = "Salesforce/blip-image-captioning-base"

    # Module 3 RAG Configuration
    RAG_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RAG_GENERATION_MODEL: str = "google/flan-t5-base"
    RAG_CHUNK_SIZE: int = 500
    RAG_CHUNK_OVERLAP: int = 80
    RAG_TOP_K: int = 5
    RAG_SIMILARITY_THRESHOLD: float = 0.25

    # Module 4 / V Offline & Fine-Tuned Models
    OFFLINE_MODEL_ID: str = "Qwen/Qwen2.5-0.5B-Instruct"
    OFFLINE_MODEL_LOCAL_DIR: str = "./data/models/qwen2.5-0.5b-instruct"
    OFFLINE_ADAPTER_DIR: str = "./data/models/qwen2.5-0.5b-voicemate-lora"
    OPENFRONTIER_ADAPTER_DIR: str = "./checkpoints/openfrontier/best_adapter"

    # Module VI Observability, Reliability & MCP
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_PROJECT: str = "voicemate-ai"
    STORE_PROMPT_CONTENT_IN_LOGS: bool = False  # Privacy-first default
    KILL_SWITCH_ENABLED: bool = False
    PROVIDER_TIMEOUT_SECONDS: float = 20.0
    PROVIDER_MAX_RETRIES: int = 2
    MCP_TIMEOUT_SECONDS: float = 10.0

    # Uploads
    MAX_UPLOAD_SIZE_MB: int = 50

    # Verified Pricing Overrides (JSON string optional; never invent prices)
    VERIFIED_PRICING_JSON: str = ""

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.APP_ENV.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
