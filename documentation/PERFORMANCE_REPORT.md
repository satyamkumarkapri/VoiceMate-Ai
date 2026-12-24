# VoiceMate AI – Performance Report (MacBook Air M3 / 16 GB RAM)

- **Frontend Code Splitting**: All 23 pages are lazy-loaded via `React.lazy` + `Suspense`, splitting the Vite production bundle into 1–9 KB gzipped route chunks (`1.88s` build time).
- **Lazy Model Loading**: Module 1–4 microservices load models on demand per service rather than loading all weights simultaneously.
- **Measured Inference & Retrieval Latencies**:
  - Encoder-Only Transformer: `0.32 ms / sample` (`~593 MB` peak RAM)
  - Encoder-Decoder Simplifier: `19.18 ms / sample` (`~1.1 GB` peak RAM)
  - Module 3 RAG (100-Q average): `520.05 ms`
  - Module 4 Offline `Qwen2.5-0.5B`: `~3.04 s` (`~2.22 GB` peak RAM)
  - MongoDB Atlas ping latency: `72–533 ms`
