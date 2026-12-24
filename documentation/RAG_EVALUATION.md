# Module 3 – 100-Question Multi-Subject RAG Evaluation (`evaluation/rag_100_evaluation.json`)

## Enhancements Implemented
- Hybrid retrieval + reranking in `services/module3_service/rag_engine.py`: combines ChromaDB cosine similarity (`0.75`) with lexical query-term overlap (`0.25`) and supports metadata filtering (`document_filter`).
- Multi-format corpus (`TXT`, `DOCX`, `JSON`) across 6 subjects: Mathematics, Computer Science, Physics, Chemistry, Biology, and Engineering.

## Measured Results (100 Questions)
| Metric | Value |
|---|---|
| Total Questions | 100 |
| Subjects Covered | 6 |
| Retrieval Hit Rate | **99.0%** (`0.99`) |
| Recall@5 | **99.0%** (`0.99`) |
| Mean Reciprocal Rank (MRR) | **0.965** |
| Answer Faithfulness | **89.48%** (`0.8948`) |
| Citation Correctness | **94.0%** (`0.94`) |
| Avg Retrieval + Generation Latency | `520.05 ms` |
