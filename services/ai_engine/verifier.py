"""Entity Disambiguation, Source Reliability Ranking, Citation Validation & Abstention."""
import re
from typing import Dict, List, Optional, Tuple

ABSTENTION_MESSAGE = "I couldn't verify that information from reliable sources."

REPUTABLE_DOMAINS = {
    "edu": 4,
    "gov": 4,
    "wikipedia.org": 3,
    "arxiv.org": 4,
    "github.com": 3,
    "linkedin.com": 3,
    "docs.python.org": 4,
    "pytorch.org": 4,
    "docs.pytorch.org": 4,
    "huggingface.co": 3,
}


def source_reliability_tier(domain: str) -> str:
    d = (domain or "").lower()
    if d.endswith(".edu") or d.endswith(".ac.in") or d.endswith(".gov"):
        return "official_institutional"
    if any(k in d for k in ("linkedin.com", "github.com", "orcid.org", "scholar.google")):
        return "verified_profile"
    if any(k in d for k in ("arxiv.org", "wikipedia.org", "pytorch.org", "python.org", "huggingface.co")):
        return "reputable_reference"
    return "general_web"


def _exact_entity_in_source(entity_name: str, src: Dict) -> bool:
    """Require full multi-token entity match so similar names (e.g. 'Satyam Kumar') are not confused."""
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", entity_name) if len(t) > 1]
    if not tokens:
        return False
    full_phrase = " ".join(tokens)
    compact_phrase = "".join(tokens)

    haystack_text = " ".join(
        [
            str(src.get("title") or ""),
            str(src.get("snippet") or ""),
            str(src.get("content") or ""),
        ]
    ).lower()
    haystack_norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", haystack_text)).strip()
    url_norm = re.sub(r"[^a-z0-9]+", "", str(src.get("url") or "").lower())

    if full_phrase in haystack_norm or compact_phrase in url_norm:
        return True
    # Also accept if ALL tokens of a multi-word name appear within the title itself
    title_norm = re.sub(r"[^a-z0-9]+", " ", str(src.get("title") or "").lower())
    if len(tokens) >= 2 and all(re.search(rf"\b{re.escape(t)}\b", title_norm) for t in tokens):
        return True
    return False


def filter_sources_for_entity(entity_name: Optional[str], sources: List[Dict]) -> Tuple[List[Dict], Dict]:
    """Filter out unrelated people/entities and rank remaining sources by reliability."""
    if not entity_name:
        return sources, {"entity_disambiguation": "not_applicable", "rejected_count": 0}

    matched: List[Dict] = []
    rejected = 0
    for s in sources:
        if _exact_entity_in_source(entity_name, s):
            s_copy = dict(s)
            s_copy["reliability_tier"] = source_reliability_tier(s.get("domain", ""))
            matched.append(s_copy)
        else:
            rejected += 1

    tier_order = {
        "official_institutional": 4,
        "verified_profile": 3,
        "reputable_reference": 2,
        "general_web": 1,
    }
    matched.sort(key=lambda x: tier_order.get(x.get("reliability_tier", "general_web"), 1), reverse=True)
    return matched, {
        "entity_disambiguation": "exact_match_enforced",
        "target_entity": entity_name,
        "matched_count": len(matched),
        "rejected_count": rejected,
    }


def assess_evidence(
    category: str,
    entity_name: Optional[str],
    sources: List[Dict],
) -> Dict:
    """Assess evidence sufficiency without fabricating arbitrary percentage scores."""
    if category in (
        "mathematical",
        "personal_profile",
        "academic",
        "programming_technical",
        "general_knowledge",
        "location_geography",
        "career_guidance",
        "competitive_exams",
        "health_medicine",
        "law_government",
        "business_economics",
        "humanities_social",
        "creative_professional",
    ):
        return {
            "sufficient": True,
            "evidence_level": "tool_or_model_grounded" if category != "mathematical" else "exact_computation",
            "source_count": len(sources),
            "identity_match": "not_applicable",
            "uncertainty_notice": None,
        }

    if category == "uploaded_documents":
        if not sources:
            return {
                "sufficient": False,
                "evidence_level": "insufficient",
                "source_count": 0,
                "identity_match": "not_applicable",
                "uncertainty_notice": "Your uploaded documents do not contain enough information to answer this question.",
            }
        return {
            "sufficient": True,
            "evidence_level": "document_grounded",
            "source_count": len(sources),
            "identity_match": "not_applicable",
            "uncertainty_notice": None,
        }

    # Web / Person / Org / Research
    if not sources:
        reason = (
            f"No reliable public sources matched the exact identity '{entity_name}'."
            if entity_name
            else "No reliable external sources were retrieved for this query."
        )
        return {
            "sufficient": False,
            "evidence_level": "insufficient",
            "source_count": 0,
            "identity_match": "unverified" if entity_name else "not_applicable",
            "uncertainty_notice": reason,
        }

    notice = None
    if len(sources) == 1:
        notice = "Based on a single retrieved public source; additional independent verification was not found."

    return {
        "sufficient": True,
        "evidence_level": "multi_source" if len(sources) >= 2 else "single_source",
        "source_count": len(sources),
        "identity_match": "exact_match" if entity_name else "not_applicable",
        "uncertainty_notice": notice,
    }


def validate_citations_strict(answer: str, citations: List[Dict]) -> Tuple[str, List[Dict]]:
    """Strip invalid [n] markers and remove unreferenced or fabricated citations."""
    max_idx = len(citations)
    used_indices = set()

    def _repl(match: re.Match) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= max_idx:
            used_indices.add(idx)
            return match.group(0)
        return ""

    cleaned = re.sub(r"\[(\d+)\]", _repl, answer)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    # Keep only citations that have a valid URL (for web/academic) or document source, and were cited or are top-ranked
    valid_citations = []
    for c in citations:
        if c.get("source_type") == "document" or str(c.get("url") or "").startswith("http"):
            if not used_indices or c.get("index") in used_indices:
                valid_citations.append(c)

    return cleaned, valid_citations
