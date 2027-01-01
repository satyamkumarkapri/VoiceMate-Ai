"""10-Category Intelligent Question Classifier for factual routing."""
import re
from typing import Dict, Optional

from services.ai_engine.calculator import try_evaluate_math

PERSON_PATTERNS = [
    re.compile(r"^\s*(?:who\s+is|who\s+was|tell\s+me\s+about|biography\s+of)\s+([A-Za-z][A-Za-z.\s'-]{1,60})\??\s*$", re.I),
    re.compile(r"^\s*what\s+(?:does|is|has)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,4})\s+(?:do|studying|built|work|known\s+for)\??\s*$"),
]

ORG_PATTERNS = [
    re.compile(r"\b(?:company|organization|startup|founded|headquarters|ceo\s+of|inc\.|corp\.|ltd\.)\b", re.I),
]

INSTITUTION_PATTERNS = [
    re.compile(
        r"\b(?:university|college|school|institute|academy|vidyalaya|polytechnic|"
        r"iit|nit|iiit|bits|campus|admission\s+requirements|examination\s+pattern|"
        r"affiliated\s+to|compare\s+.*\buniversit|b\.?tech\s+programme)\b",
        re.I,
    ),
]

SYLLABUS_PATTERNS = [
    re.compile(
        r"\b(?:syllabus|curriculum|subjects\s+in|unit\s*[1-5i]+|module\s*[1-5]|"
        r"course\s+outcomes?|academic\s+regulations?|r20|r22|r23|r18|cbcs|"
        r"b\.?tech|b\.?e\.|bca|mca|mba|bba|b\.?sc|m\.?sc)\b",
        re.I,
    ),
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

HEALTH_PATTERNS = [
    re.compile(r"\b(?:anatomy|physiology|nutrition|vitamin|disease|symptom|diagnosis|medical|medicine|vaccine|immunity|cardiovascular|diabetes|public\s+health|pharmacology)\b", re.I),
]

LAW_GOV_PATTERNS = [
    re.compile(r"\b(?:constitution|constitutional|statute|jurisdiction|parliament|supreme\s+court|fundamental\s+rights|contract\s+law|criminal\s+law|ipc|bns|public\s+administration|treaty|international\s+relations|legislation)\b", re.I),
]

BUSINESS_ECON_PATTERNS = [
    re.compile(r"\b(?:economics|inflation|gdp|supply\s+and\s+demand|accounting|balance\s+sheet|roi|marketing|entrepreneurship|startup|business\s+strategy|product\s+management|finance|interest\s+rate)\b", re.I),
]

HUMANITIES_PATTERNS = [
    re.compile(r"\b(?:history|industrial\s+revolution|world\s+war|geography|sociology|psychology|philosophy|ethics|literature|poetry|linguistics|civilization)\b", re.I),
]

CREATIVE_PATTERNS = [
    re.compile(r"\b(?:write\s+(?:a|an|me)|draft\s+(?:a|an)|story|essay|email|cover\s+letter|brainstorm|presentation\s+outline|speech\s+script)\b", re.I),
]


def extract_education_context(query: str) -> Dict[str, Optional[str]]:
    """Extract institution, programme, branch, year/semester, regulation, and subject from a study query."""
    q = query.strip()
    prog_m = re.search(r"\b(B\.?Tech|B\.?E\.?|BCA|MCA|MBA|BBA|B\.?Sc\.?|M\.?Sc\.?|M\.?Tech|Ph\.?D\.?)\b", q, re.I)
    branch_m = re.search(r"\b(CSE|ECE|EEE|IT|ME|CE|AI|AIML|DS|Data Science|Civil|Mechanical|Computer Science)\b", q, re.I)
    sem_m = re.search(r"\b(\d+(?:st|nd|rd|th)?\s*(?:year|sem(?:ester)?)|sem(?:ester)?\s*\d+)\b", q, re.I)
    reg_m = re.search(r"\b(R\d{2}|CBCS|NEP\s*2020)\b", q, re.I)
    inst_m = re.search(
        r"([A-Z][A-Za-z0-9'.&-]+(?:\s+[A-Z][A-Za-z0-9'.&-]+){0,6}\s+"
        r"(?:University|College|School|Institute|Academy|Vidyalaya|Polytechnic)(?:,\s*[A-Za-z\s]+)?)",
        q,
    )
    return {
        "institution": inst_m.group(1).strip().rstrip("?.!") if inst_m else None,
        "programme": prog_m.group(1) if prog_m else None,
        "branch": branch_m.group(1) if branch_m else None,
        "semester_or_year": sem_m.group(1) if sem_m else None,
        "regulation": reg_m.group(1).upper() if reg_m else None,
    }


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

    if any(p.search(q) for p in SYLLABUS_PATTERNS):
        return {"category": "syllabus_curriculum", "route": "web", "entity": None}

    if any(p.search(q) for p in INSTITUTION_PATTERNS):
        return {"category": "educational_institution", "route": "web", "entity": None}

    if any(p.search(q) for p in ORG_PATTERNS):
        return {"category": "company_organization", "route": "web", "entity": None}

    if any(p.search(q) for p in HEALTH_PATTERNS):
        return {"category": "health_medicine", "route": "general", "entity": None}

    if any(p.search(q) for p in LAW_GOV_PATTERNS):
        return {"category": "law_government", "route": "general", "entity": None}

    if any(p.search(q) for p in CREATIVE_PATTERNS):
        return {"category": "creative_professional", "route": "general", "entity": None}

    if any(p.search(q) for p in BUSINESS_ECON_PATTERNS):
        return {"category": "business_economics", "route": "general", "entity": None}

    if any(p.search(q) for p in HUMANITIES_PATTERNS):
        return {"category": "humanities_social", "route": "general", "entity": None}

    if any(p.search(q) for p in PROGRAMMING_PATTERNS):
        return {"category": "programming_technical", "route": "general", "entity": None}

    if any(p.search(q) for p in ACADEMIC_PATTERNS):
        return {"category": "academic", "route": "general", "entity": None}

    return {"category": "general_knowledge", "route": "general", "entity": None}
