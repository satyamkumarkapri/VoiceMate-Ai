# Module 3 – RAG Evaluation Report

## Evaluation Setup
- **Knowledge Base**: 4 educational note files (`biology_notes.txt`, `physics_notes.txt`, `computer_science_notes.txt`, `chemistry_notes.txt`)
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Store**: ChromaDB (`voicemate_study_docs`, cosine space)
- **Generator**: `google/flan-t5-base`
- **Test Set**: 20 educational questions (`services/module3_service/evaluate_rag.py`)

## Measured Results
| Metric | Value |
|---|---|
| Total Questions | 20 |
| Retrieval Hit Rate | 100.0% (1.0) |
| Recall@5 | 100.0% (1.0) |
| Answer Faithfulness (token overlap) | 85.74% (0.8574) |
| Citation Correctness | 100.0% (1.0) |

Full per-question results are stored in `data/results/module3_rag_evaluation.json`.
