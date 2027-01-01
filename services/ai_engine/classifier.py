"""10-Category Intelligent Question Classifier for factual routing."""
import re
from typing import Dict, Optional

from services.ai_engine.calculator import try_evaluate_math

PERSON_PATTERNS = [
    re.compile(r"^\s*(?:who\s+is|who\s+was|tell\s+me\s+about|biography\s+of)\s+([A-Za-z][A-Za-z.\s'-]{1,60})\??\s*$", re.I),
    re.compile(r"^\s*what\s+(?:does|is|has)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,4})\s+(?:do|studying|built|work|known\s+for)\??\s*$"),
]

ORG_PATTERNS = [
    re.compile(r"\b(?:company|organization|startup|founded|headquarters|ceo\s+of|university|inc\.|corp\.|ltd\.)\b", re.I),
]

PROFILE_PATTERNS = [
    re.compile(r"\b(?:my\s+profile|my\s+account|who\s+am\s+i|my\s+email|my\s+role|my\s+learning\s+history)\b", re.I),
]

DOC_PATTERNS = [
    re.compile(r"\b(?:my\s+document|my\s+documents|my\s+notes|uploaded\s+pdf|uploaded\s+file|from\s+my\s+notes|in\s+my\s+notes|uploaded\s+notes)\b", re.I),
]

CURRENT_PATTERNS = [
    re.compile(r"\b(?:latest|current|today|news|recent|2025|2026|2027|price\s+of|weather|release\s+date|update)\b", re.I),
]

RESEARCH_PATTERNS = [
    re.compile(r"\b(?:research\s+paper|arxiv|deep\s+research|literature\s+review|compare\s+evidence|survey\s+of)\b", re.I),
]

PROGRAMMING_PATTERNS = [
    re.compile(r"\b(?:python|javascript|typescript|react|fastapi|pytorch|sql|docker|kubernetes|git|algorithm|code|bug|exception|stack\s+trace|api)\b", re.I),
]

ACADEMIC_PATTERNS = [
    re.compile(r"\b(?:explain|define|what\s+is\s+(?:a|an|the)|theorem|photosynthesis|mitosis|calculus|derivative|integral|gravity|entropy|transformer|attention)\b", re.I),
]


def extract_person_entity(query: str) -> Optional[str]:
    q = query.strip()
    for pat in PERSON_PATTERNS:
        m = pat.match(q)
        if m:
            candidate = m.group(1).strip().rstrip("?.!")
            # Exclude obvious non-person nouns
            lowered = candidate.lower()
            if any(w in lowered.split() for w in ("a", "an", "the", "this", "that", "it", "ai", "ml", "rag")):
                return None
            return candidate
    return None


def classify_question(query: str, mode: str = "auto") -> Dict[str, Optional[str]]:
    """Classify query into one of 10 categories and extract optional entity."""
    q = query.strip()
    entity = extract_person_entity(q)

    if mode == "documents":
        return {"category": "uploaded_documents", "route": "documents", "entity": entity}
    if mode == "deep_research":
        return {"category": "research", "route": "deep_research", "entity": entity}
    if mode == "web":
        cat = "person_identity" if entity else "current_information"
        return {"category": cat, "route": "web", "entity": entity}
    if mode == "general":
        return {"category": "general_knowledge", "route": "general", "entity": entity}

    # Auto mode classification
    if try_evaluate_math(q) is not None:
        return {"category": "mathematical", "route": "math", "entity": None}

    if any(p.search(q) for p in PROFILE_PATTERNS):
        return {"category": "personal_profile", "route": "profile", "entity": None}

    if any(p.search(q) for p in DOC_PATTERNS):
        return {"category": "uploaded_documents", "route": "documents", "entity": None}

    if entity:
        return {"category": "person_identity", "route": "web", "entity": entity}

    if any(p.search(q) for p in RESEARCH_PATTERNS):
        return {"category": "research", "route": "deep_research", "entity": None}

    if any(p.search(q) for p in CURRENT_PATTERNS):
        return {"category": "current_information", "route": "web", "entity": None}

    if any(p.search(q) for p in ORG_PATTERNS):
        return {"category": "company_organization", "route": "web", "entity": None}

    if any(p.search(q) for p in PROGRAMMING_PATTERNS):
        return {"category": "programming_technical", "route": "general", "entity": None}

    if any(p.search(q) for p in ACADEMIC_PATTERNS):
        return {"category": "academic", "route": "general", "entity": None}

    return {"category": "general_knowledge", "route": "general", "entity": None}
