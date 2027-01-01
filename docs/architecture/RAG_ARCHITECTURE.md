# RAG & Syllabus Architecture

1. **Ingestion (`services/labs_service/module3_lab.py`)**: Accepts PDF, DOCX, TXT, CSV, JSON, and images (with RapidOCR when installed).
2. **Syllabus Metadata Extraction (`services/ai_engine/syllabus_engine.py`)**: Parses `institution`, `programme`, `branch`, `semester`, `regulation`, `academic_year`, `units`, and `course_outcomes` (`CO1`–`CO6`) into chunk metadata and `SyllabusIndex`.
3. **Hybrid Retrieval**: Combines dense embeddings (`all-MiniLM-L6-v2` or `TfidfVectorizer + TruncatedSVD`), sparse TF-IDF, and BM25 (`rank_bm25`) with user ownership isolation (`owner_id`).
4. **Grounded Generation & Citation Validation (`services/ai_engine/verifier.py`)**: Strips fabricated `[n]` markers and unverified URLs via `validate_citations_strict`.
