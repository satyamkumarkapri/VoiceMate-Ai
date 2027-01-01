"""Syllabus Intelligence Engine: extracts institution, programme, branch, semester, units & COs."""
import re
from typing import Any, Dict, List, Optional

from services.ai_engine.classifier import extract_education_context


def parse_syllabus_metadata(filename: str, text: str) -> Dict[str, Any]:
    """Extract structured syllabus metadata from an uploaded PDF/DOCX/TXT document."""
    head = text[:3000]
    ctx = extract_education_context(f"{filename} {head}")

    year_m = re.search(r"\b(20\d{2}\s*[-–]\s*20\d{2}|20\d{2})\b", head)
    units = re.findall(r"(?im)^\s*(?:unit|module)\s*[-:]?\s*(?:[ivx]+|\d+)\s*[:.-]?\s*([^\n]{3,90})", text)
    cos = re.findall(r"(?im)\b(CO\s*\d+)\s*[:.-]\s*([^\n]{5,140})", text)

    return {
        "document": filename,
        "institution": ctx.get("institution") or "",
        "programme": ctx.get("programme") or "",
        "branch": ctx.get("branch") or "",
        "semester": ctx.get("semester_or_year") or "",
        "regulation": ctx.get("regulation") or "",
        "academic_year": year_m.group(1) if year_m else "",
        "units": [u.strip() for u in units[:12]],
        "course_outcomes": [f"{co}: {desc.strip()}" for co, desc in cos[:8]],
    }


class SyllabusIndex:
    """In-memory metadata index for uploaded syllabi (scoped by user_id)."""

    def __init__(self) -> None:
        self._records: List[Dict[str, Any]] = []

    def index_document(self, user_id: str, filename: str, text: str) -> Dict[str, Any]:
        meta = parse_syllabus_metadata(filename, text)
        meta["user_id"] = user_id
        self._records = [r for r in self._records if not (r["user_id"] == user_id and r["document"] == filename)]
        self._records.append(meta)
        return meta

    def filter_matching_documents(
        self,
        user_id: str,
        institution: Optional[str] = None,
        programme: Optional[str] = None,
        branch: Optional[str] = None,
        semester: Optional[str] = None,
        regulation: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        matches = [r for r in self._records if r.get("user_id") == user_id]
        for key, val in (
            ("institution", institution),
            ("programme", programme),
            ("branch", branch),
            ("semester", semester),
            ("regulation", regulation),
        ):
            if val:
                v_low = val.lower()
                narrowed = [r for r in matches if v_low in (r.get(key) or "").lower()]
                if narrowed:
                    matches = narrowed
        return matches


syllabus_index = SyllabusIndex()
