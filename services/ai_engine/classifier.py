"""Universal Intelligent Question Classifier, Depth Detector & Follow-up Resolver."""
import re
from typing import Dict, List, Optional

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

COMPARISON_PATTERNS = [
    re.compile(r"\b(?:compare|comparison|versus|vs\.?|difference\s+between|pros\s+and\s+cons|better\s+than)\b", re.I),
]

LOCATION_PATTERNS = [
    re.compile(r"\b(?:where\s+is|located\s+in|capital\s+of|which\s+state|which\s+country|geography\s+of|coordinates\s+of)\b", re.I),
]

TRAVEL_PATTERNS = [
    re.compile(r"\b(?:how\s+to\s+reach|nearest\s+airport|railway\s+station|train\s+to|flight\s+to|distance\s+between|travel\s+to|route\s+from)\b", re.I),
]

CAREER_PATTERNS = [
    re.compile(r"\b(?:career\s+in|roadmap\s+for|interview\s+prep|resume|skills\s+needed\s+for|job\s+roles?|salary\s+for)\b", re.I),
]

EXAM_PATTERNS = [
    re.compile(r"\b(?:jee|neet|gate|upsc|cat|ielts|gre|ssc|competitive\s+exam|exam\s+preparation|mock\s+test)\b", re.I),
]

FOLLOWUP_REF_PATTERN = re.compile(
    r"\b(?:it|its|that|this|they|their|them|those|these|second\s+point|first\s+point|third\s+point|"
    r"previous|above|explain\s+more|more\s+details|what\s+about|how\s+about|elaborate)\b",
    re.I,
)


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


def detect_response_preferences(query: str, category: str, concise: bool = False) -> Dict[str, str]:
    """Detect requested depth/length and ideal structured response format."""
    q = query.lower()
    if concise or re.search(r"\b(?:in\s+short|briefly|short\s+answer|one\s+line|two\s+lines|tl;?dr|summarize\s+briefly)\b", q):
        depth = "short"
    elif re.search(r"\b(?:beginner|simple\s+terms|easy\s+language|like\s+i'?m\s+5|eli5|basics?)\b", q):
        depth = "beginner"
    elif re.search(r"\b(?:advanced|deep\s+dive|rigorous|graduate|research\s+level)\b", q):
        depth = "advanced"
    elif re.search(r"\b(?:detailed|in\s+detail|complete|10\s*marks?|step\s*by\s*step|comprehensive)\b", q):
        depth = "detailed"
    else:
        depth = "balanced"

    if any(p.search(query) for p in COMPARISON_PATTERNS):
        fmt = "comparison"
    elif category in ("educational_institution", "syllabus_curriculum"):
        fmt = "college_university"
    elif category in ("location_geography", "travel_transportation"):
        fmt = "location"
    elif category == "programming_technical":
        fmt = "technical"
    elif category in ("academic", "competitive_exams", "health_medicine", "law_government", "business_economics", "humanities_social"):
        fmt = "educational"
    else:
        fmt = "ordinary"

    return {"depth": depth, "response_format": fmt}


def resolve_followup_query(query: str, history: Optional[List[Dict]] = None) -> Dict[str, Optional[str]]:
    """Resolve follow-up references like 'it', 'that college', or 'explain the second point' using recent history."""
    q = query.strip()
    if not history or not FOLLOWUP_REF_PATTERN.search(q):
        return {"effective_query": q, "is_followup": False, "prior_subject": None}

    prior_user_msgs = [
        str(m.get("content", "")).strip()
        for m in history[-6:]
        if m.get("role") == "user" and str(m.get("content", "")).strip()
    ]
    if not prior_user_msgs:
        return {"effective_query": q, "is_followup": False, "prior_subject": None}

    prior_subject = prior_user_msgs[-1][:140]
    effective_query = f"{prior_subject} — follow-up: {q}"
    return {"effective_query": effective_query, "is_followup": True, "prior_subject": prior_subject}


def classify_question(
    query: str,
    mode: str = "auto",
    history: Optional[List[Dict]] = None,
    concise: bool = False,
) -> Dict[str, Optional[str]]:
    """Classify query into intent, category, route, entity, and response format."""
    followup = resolve_followup_query(query, history)
    q = query.strip()
    effective_q = followup["effective_query"] or q
    entity = extract_person_entity(q) or (extract_person_entity(effective_q) if followup["is_followup"] else None)

    def _finish(category: str, route: str, ent: Optional[str] = None) -> Dict[str, Optional[str]]:
        prefs = detect_response_preferences(q, category, concise=concise)
        return {
            "category": category,
            "route": route,
            "entity": ent,
            "response_format": prefs["response_format"],
            "depth": prefs["depth"],
            "is_followup": "true" if followup["is_followup"] else "false",
            "effective_query": effective_q,
        }

    if mode == "documents":
        return _finish("uploaded_documents", "documents", entity)
    if mode == "deep_research":
        return _finish("research", "deep_research", entity)
    if mode == "web":
        cat = "person_identity" if entity else "current_information"
        return _finish(cat, "web", entity)
    if mode == "general":
        return _finish("general_knowledge", "general", entity)

    # Auto mode classification (check current query first, then resolved follow-up context)
    if try_evaluate_math(q) is not None:
        return _finish("mathematical", "math", None)

    if any(p.search(q) for p in PROFILE_PATTERNS):
        return _finish("personal_profile", "profile", None)

    if any(p.search(q) for p in DOC_PATTERNS):
        return _finish("uploaded_documents", "documents", None)

    if entity:
        return _finish("person_identity", "web", entity)

    if any(p.search(q) for p in RESEARCH_PATTERNS):
        return _finish("research", "deep_research", None)

    if any(p.search(q) for p in CURRENT_PATTERNS):
        return _finish("current_information", "web", None)

    if any(p.search(effective_q) for p in SYLLABUS_PATTERNS):
        return _finish("syllabus_curriculum", "web", None)

    if any(p.search(effective_q) for p in INSTITUTION_PATTERNS):
        return _finish("educational_institution", "web", None)

    if any(p.search(q) for p in LOCATION_PATTERNS):
        return _finish("location_geography", "general", None)

    if any(p.search(q) for p in TRAVEL_PATTERNS):
        return _finish("travel_transportation", "web", None)

    if any(p.search(effective_q) for p in ORG_PATTERNS):
        return _finish("company_organization", "web", None)

    if any(p.search(effective_q) for p in EXAM_PATTERNS):
        return _finish("competitive_exams", "general", None)

    if any(p.search(effective_q) for p in CAREER_PATTERNS):
        return _finish("career_guidance", "general", None)

    if any(p.search(effective_q) for p in HEALTH_PATTERNS):
        return _finish("health_medicine", "general", None)

    if any(p.search(effective_q) for p in LAW_GOV_PATTERNS):
        return _finish("law_government", "general", None)

    if any(p.search(q) for p in CREATIVE_PATTERNS):
        return _finish("creative_professional", "general", None)

    if any(p.search(effective_q) for p in BUSINESS_ECON_PATTERNS):
        return _finish("business_economics", "general", None)

    if any(p.search(effective_q) for p in HUMANITIES_PATTERNS):
        return _finish("humanities_social", "general", None)

    if any(p.search(effective_q) for p in PROGRAMMING_PATTERNS):
        return _finish("programming_technical", "general", None)

    if any(p.search(effective_q) for p in ACADEMIC_PATTERNS):
        return _finish("academic", "general", None)

    return _finish("general_knowledge", "general", None)
