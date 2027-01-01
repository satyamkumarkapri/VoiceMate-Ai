# Final Repository Structure

```text
VoiceMate-Ai/
├── frontend/                  # React + Vite + TypeScript + Tailwind CSS UI
│   ├── src/
│   │   ├── components/        # AppLayout (Light/Dark/High-Contrast + Drawers), SpeechControls, UI
│   │   ├── context/           # AuthContext, AccessibilityContext
│   │   ├── pages/             # AIChatPage, Search, DeepResearch, Docs, Voice, Labs (Modules I–VI)
│   │   ├── services/          # apiClient.ts
│   │   └── index.css          # Central theme tokens & responsive prose rules
│   ├── package.json
│   └── vite.config.ts
├── backend/app/
│   ├── ai/                    # model_router, model_registry, conversation_engine, fallback_manager
│   ├── database/              # MongoDB connection helpers
│   └── providers/             # Gemini, NVIDIA NIM, Groq, Cloudflare Workers AI, Local Qwen
├── services/
│   ├── ai_engine/             # Chat, Search, Deep Research, Syllabus Engine, Verifier
│   ├── api_gateway/           # Gateway router
│   ├── auth_service/          # JWT + Argon2 + RBAC + Production-guarded demo seeding
│   ├── labs_service/          # Modules I–VI interactive labs & RAG platform
│   ├── module1_service..4_service/
│   └── shared/                # Config, database, schemas, security
├── datasets/                  # Multi-domain curated datasets, rag_corpus, evaluation, manifests
├── training/                  # Training configs, preprocessing, streaming, OpenFrontier & multi-domain
├── checkpoints/               # encoder_best.pt, decoder_best.pt, seq2seq_best.pt, LoRA adapters
├── evaluation/                # Held-out evaluation runners (100-Q education, 11-domain)
├── docs/                      # Clean reference docs (architecture, setup, features, training, academic)
├── reports/                   # Audit, evaluation, cleanup, and test reports
├── docker/ & nginx/ & terraform/
├── tests/                     # Automated unit, integration, security & live provider suites
├── .github/workflows/         # CI (ci.yml) & Security Scans (security.yml)
├── .env.example & .env.production.example
├── docker-compose.yml & run_local.py & train_all.py
└── README.md & CONTRIBUTING.md & LICENSE
```
