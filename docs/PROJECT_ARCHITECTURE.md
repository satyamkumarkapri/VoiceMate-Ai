# VoiceMate AI — System Architecture

```mermaid
flowchart TD
    UI["React 19 + Vite + TypeScript + Tailwind v4<br/>(Cream/Beige/Olive/Teal/Navy · Accessible WCAG UI)"]
    API["FastAPI Layer<br/>(run_local.py unified OR services/api_gateway microservices)"]
    AUTH["Auth & RBAC<br/>(Argon2id, JWT + Refresh Rotation, Reset Tokens)"]
    SAFE["Safety & Platform Ops<br/>(Injection Guard, Kill Switch, Rate Limit, Circuit Breaker, Observability, MCP)"]
    ROUTER["Intelligent Policy Router<br/>(Math AST · RAG · Search · Tokenizers · PyTorch Labs · LLM)"]
    
    subgraph LABS["Six-Module GenAI Laboratories"]
        M1["Module I: Tokenizers & Economics<br/>(HF BPE/WordPiece/Unigram EN/TE/HI)"]
        M2["Module II: Custom PyTorch Transformers<br/>(Encoder / Decoder / Seq2Seq + QKV Attention)"]
        M3["Module III: RAG & Vector Stores<br/>(BM25 + TF-IDF + Dense + Citations + NDCG)"]
        M4["Module IV: Prompt Studio<br/>(Versioning, Pydantic Retry, Safe Tools, Red-Team)"]
        M5["Module V: Fine-Tuning Lab<br/>(OpenFrontier Audit, LoRA Smoke, DPO Math)"]
    end

    subgraph DATA["Data & Storage Layer"]
        MONGO["MongoDB Primary<br/>(or explicit SQLite dev fallback)"]
        VS["Vector Stores<br/>(Local Numpy / ChromaDB / Optional Atlas & pgvector)"]
        CKPT["PyTorch Checkpoints<br/>(encoder/decoder/seq2seq/offline_lora_best)"]
    end

    subgraph EXT["Optional External Providers"]
        GEM["Google Gemini API"]
        OAI["OpenAI API"]
        FC["Firecrawl v2 Search/Scrape"]
        LF["Langfuse / LangSmith"]
    end

    UI --> API
    API --> AUTH
    API --> SAFE
    SAFE --> ROUTER
    ROUTER --> LABS
    ROUTER --> EXT
    AUTH --> MONGO
    M3 --> VS
    M2 --> CKPT
    M5 --> CKPT
    SAFE --> LF
```

## Layer Separation
1. **Presentation Layer (`frontend/src/`)**: Lazy-loaded React pages sharing unified Cream/White/Beige/Olive/Teal/Navy design tokens, `AccessibilityContext` (TTS, font scale, dark/high-contrast, reduced-motion, `Alt+S`/`Alt+R`), and `AuthContext`.
2. **API & Gateway Layer (`run_local.py`, `services/api_gateway/main.py`)**: Typed FastAPI contracts, CORS restrictions, sliding-window rate limiting, correlation IDs (`X-Correlation-ID`), unified error envelope.
3. **Security & Auth Layer (`services/auth_service/`, `services/shared/security.py`)**: Argon2id hashing, JWT access+refresh rotation, RBAC (`student`, `mentor`, `admin`), single-use expiring hashed password-reset tokens, ownership checks on documents/conversations.
4. **Orchestration & Routing Layer (`services/ai_engine/router.py`, `services/platform_ops/reliability.py`)**: Routes math queries to safe AST parser, private questions to RAG, live queries to Firecrawl/Wikipedia/arXiv, and model selection via explicit scored policy.
5. **Six-Module Labs Layer (`services/labs_service/`, `ml/module2/`)**: Clean domain modules with zero fake outputs, lazy optional imports for heavy ML libs, and CPU-only laptop compatibility.
6. **Persistence Layer (`backend/app/database/mongodb.py`, `services/shared/local_store.py`, `services/module3_service/vector_stores.py`)**: MongoDB primary system of record; explicit dev-only SQLite fallback (honestly surfaced in health API); cleanly separated vector store backends.
7. **DevOps & IaC (`docker/`, `.github/workflows/`, `terraform/`)**: Hardened non-root containers, CI/security workflows, and optional least-privilege AWS Terraform modules.
