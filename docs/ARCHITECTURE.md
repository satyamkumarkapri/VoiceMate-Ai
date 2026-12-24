# VoiceMate AI – System Architecture

## Microservices Topology

```mermaid
flowchart LR
    User["Visually Impaired Learner / Mentor / Admin"] --> Nginx["Nginx Reverse Proxy (:80)"]
    Nginx --> Frontend["React + Vite Frontend (:80 internal)"]
    Nginx --> Gateway["API Gateway (:8000)"]
    Gateway --> Auth["Auth Service (:8001)"]
    Gateway --> M1["Module 1 Multimodal (:8002)"]
    Gateway --> M2["Module 2 Custom Transformers (:8003)"]
    Gateway --> M3["Module 3 RAG Hub (:8004)"]
    Gateway --> M4["Module 4 Offline AI (:8005)"]
    Auth --> Mongo["MongoDB (:27017 internal)"]
    M4 --> Mongo
    M3 --> Chroma["ChromaDB (:8000 internal)"]
```

## Database Schema (MongoDB)

- **`users`**: `_id` (UUID), `email` (unique), `password_hash` (Argon2id), `full_name`, `role` (`student|mentor|admin`), `is_active`, `accessibility` (font_size, high_contrast, tts_enabled, speech_rate, preferred_voice, keyboard_hints, auto_speak_answers), `created_at`.
- **`refresh_tokens`**: `token`, `user_id`, `revoked`, `created_at`.
- **`learning_history`**: `_id`, `user_id`, `module`, `action`, `input_summary`, `output_summary`, `metadata`, `created_at`.
- **`module4_ratings`**: `example_id`, `user_id`, `base_clarity_rating` (1–5), `finetuned_clarity_rating` (1–5), `created_at`.

## ChromaDB Vector Store
- Collection: `voicemate_study_docs` (cosine distance space `hnsw:space=cosine`)
- Metadata per chunk: `{"document": filename, "page": page_number, "chunk_index": idx}`.
