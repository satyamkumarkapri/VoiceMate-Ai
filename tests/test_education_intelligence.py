"""Tests for Education Intelligence, Syllabus Engine, and 100-Question Evaluation Dataset."""
import json
from pathlib import Path

import pytest

from services.ai_engine.classifier import classify_question, extract_education_context
from services.ai_engine.router import run_intelligent_answer
from services.ai_engine.syllabus_engine import SyllabusIndex, parse_syllabus_metadata


def test_100_question_eval_dataset_structure_and_routing():
    path = Path("datasets/evaluation/education_and_general_eval_100.json")
    items = json.loads(path.read_text(encoding="utf-8"))
    assert len(items) == 100

    counts = {}
    for it in items:
        counts[it["group"]] = counts.get(it["group"], 0) + 1
    assert counts == {
        "institution": 20,
        "syllabus": 20,
        "academic": 20,
        "general": 20,
        "web_research": 10,
        "uploaded_docs": 10,
    }

    # Key prompt routing checks
    assert classify_question("Give me details about Saint Joseph's School, Banka.")["category"] == "educational_institution"
    assert classify_question("Explain the complete DBMS syllabus.")["category"] == "syllabus_curriculum"
    assert classify_question("What is the syllabus for B.Tech CSE 2nd year?")["category"] == "syllabus_curriculum"
    assert classify_question("What are the subjects in B.Tech ECE?")["category"] == "syllabus_curriculum"


def test_syllabus_metadata_extraction_and_filtering():
    sample = """
    KL University - B.Tech CSE Semester 3 (R22 Regulation) 2024-2025
    Database Management Systems (DBMS)
    Unit 1: ER Modeling and Relational Algebra
    Unit 2: SQL, Normalization (1NF, 2NF, 3NF, BCNF)
    Unit 3: Transaction Management and Concurrency Control
    CO1: Design normalized relational schemas.
    CO2: Write complex SQL queries and optimize transactions.
    """
    meta = parse_syllabus_metadata("klu_r22_dbms_syllabus.pdf", sample)
    assert meta["programme"] == "B.Tech"
    assert meta["branch"] == "CSE"
    assert meta["regulation"] == "R22"
    assert len(meta["units"]) >= 3
    assert len(meta["course_outcomes"]) >= 2

    idx = SyllabusIndex()
    idx.index_document("u1", "klu_r22_dbms_syllabus.pdf", sample)
    idx.index_document("u1", "other_ece_syllabus.pdf", "B.Tech ECE Signals and Systems R20")
    cse_matches = idx.filter_matching_documents("u1", branch="CSE", regulation="R22")
    assert len(cse_matches) == 1
    assert cse_matches[0]["document"] == "klu_r22_dbms_syllabus.pdf"

    ctx = extract_education_context("What is the syllabus for KL University B.Tech CSE 2nd year R22?")
    assert ctx["programme"] == "B.Tech"
    assert ctx["branch"] == "CSE"
    assert ctx["regulation"] == "R22"


@pytest.mark.asyncio
async def test_live_education_and_syllabus_answers_do_not_blindly_abstain():
    res_dbms = await run_intelligent_answer("Explain the complete DBMS syllabus.")
    assert len(res_dbms["answer"]) > 80
    assert "couldn't verify that information from reliable sources" not in res_dbms["answer"].lower()

    res_klu = await run_intelligent_answer("Explain KL University and its B.Tech CSE programme.")
    assert len(res_klu["answer"]) > 60
    assert "couldn't verify that information from reliable sources" not in res_klu["answer"].lower()
