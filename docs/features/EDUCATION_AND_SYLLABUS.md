# Education & Syllabus Intelligence

- **Classifier (`services/ai_engine/classifier.py`)**: Detects `educational_institution` and `syllabus_curriculum` queries alongside 10 general/factual categories and extracts `institution`, `programme`, `branch`, `semester_or_year`, and `regulation`.
- **Official-Source Search (`services/ai_engine/search_engine.py`)**: Prioritizes `.edu`, `.ac.in`, `.gov`, `.gov.in`, `.nic.in`, and `.org` domains and filters out unrelated entity stubs.
- **Syllabus Engine (`services/ai_engine/syllabus_engine.py`)**: Extracts units, course outcomes (`CO1`–`CO6`), and academic metadata from uploaded syllabi.
- **Source Distinction**: Clearly separates Officially Verified facts, Uploaded Document facts, Standard Academic Curriculum, and Unverified details.
