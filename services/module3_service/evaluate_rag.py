"""20-Question RAG Evaluation Script for Module 3.

Measures:
- Retrieval Hit Rate
- Recall@5
- Answer Faithfulness (token overlap with retrieved context)
- Citation Correctness
"""
import json
import os

from services.module3_service.rag_engine import rag_engine

SAMPLE_CORPUS = {
    "biology_notes.txt": (
        "Photosynthesis is the process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen. "
        "It occurs inside organelles called chloroplasts, which contain the green pigment chlorophyll. "
        "Cellular respiration breaks down glucose in mitochondria to produce ATP, the energy currency of the cell. "
        "Mitosis produces two genetically identical daughter cells for growth and repair, whereas meiosis produces four haploid gametes for sexual reproduction. "
        "Osmosis is the movement of water molecules across a semipermeable membrane from lower solute concentration to higher solute concentration."
    ),
    "physics_notes.txt": (
        "Newton's first law states that an object remains at rest or in uniform motion unless acted upon by a net external force. "
        "Newton's second law defines force as mass times acceleration, written as F equals m times a. "
        "Ohm's law relates voltage V, current I, and resistance R through the equation V equals I times R. "
        "Kinetic energy is the energy of motion, calculated as one-half times mass times velocity squared. "
        "Sound waves are longitudinal mechanical waves that require a medium such as air or water to travel."
    ),
    "computer_science_notes.txt": (
        "A binary search algorithm finds a target value in a sorted array in O(log n) time by repeatedly dividing the search interval in half. "
        "A stack is a linear data structure that follows the Last-In, First-Out (LIFO) principle. "
        "A queue follows the First-In, First-Out (FIFO) principle. "
        "TCP is a connection-oriented transport protocol that guarantees reliable, ordered delivery of packets. "
        "Hash tables provide average O(1) lookup time by mapping keys to array indices using a hash function."
    ),
    "chemistry_notes.txt": (
        "An acid is a substance that donates protons (H+ ions) in aqueous solution, while a base accepts protons. "
        "The pH scale ranges from 0 to 14, where values below 7 are acidic, 7 is neutral, and above 7 are basic. "
        "Covalent bonds form when atoms share pairs of electrons, whereas ionic bonds form through electrostatic attraction between oppositely charged ions. "
        "Water is a polar molecule composed of two hydrogen atoms covalently bonded to one oxygen atom. "
        "Catalysts speed up chemical reactions by lowering the activation energy without being consumed."
    ),
}

EVAL_QUESTIONS = [
    ("Where does photosynthesis occur in plant cells?", "biology_notes.txt", "chloroplast"),
    ("Which pigment absorbs light during photosynthesis?", "biology_notes.txt", "chlorophyll"),
    ("What organelle produces ATP during cellular respiration?", "biology_notes.txt", "mitochondria"),
    ("How many daughter cells does mitosis produce?", "biology_notes.txt", "two"),
    ("What is osmosis?", "biology_notes.txt", "water"),
    ("What does Newton's second law state?", "physics_notes.txt", "mass"),
    ("What is the formula for Ohm's law?", "physics_notes.txt", "voltage"),
    ("How is kinetic energy calculated?", "physics_notes.txt", "velocity"),
    ("Are sound waves longitudinal or transverse?", "physics_notes.txt", "longitudinal"),
    ("What does Newton's first law describe?", "physics_notes.txt", "force"),
    ("What is the time complexity of binary search?", "computer_science_notes.txt", "log"),
    ("Which principle does a stack follow?", "computer_science_notes.txt", "lifo"),
    ("Which principle does a queue follow?", "computer_science_notes.txt", "fifo"),
    ("Why is TCP considered reliable?", "computer_science_notes.txt", "ordered"),
    ("What is the average lookup complexity of a hash table?", "computer_science_notes.txt", "o(1)"),
    ("What does an acid donate in aqueous solution?", "chemistry_notes.txt", "proton"),
    ("What pH value is neutral?", "chemistry_notes.txt", "7"),
    ("How do covalent bonds form?", "chemistry_notes.txt", "share"),
    ("What atoms make up a water molecule?", "chemistry_notes.txt", "hydrogen"),
    ("How do catalysts speed up chemical reactions?", "chemistry_notes.txt", "activation"),
]


def run_rag_evaluation(out_path: str = "data/results/module3_rag_evaluation.json") -> dict:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    for fname, text in SAMPLE_CORPUS.items():
        rag_engine.index_document(fname, text.encode("utf-8"), chunk_size=220, chunk_overlap=40)

    hits = 0
    recalls = 0
    faithful_scores = []
    citation_correct = 0
    details = []

    for q, expected_doc, keyword in EVAL_QUESTIONS:
        res = rag_engine.query(q, top_k=5, similarity_threshold=0.15)
        sources = res["sources"]
        retrieved_docs = [s["document"] for s in sources]
        combined_retrieved = " ".join(res["retrieved_chunks"]).lower()

        hit = expected_doc in retrieved_docs
        recall_kw = keyword.lower() in combined_retrieved
        cite_ok = len(sources) > 0 and sources[0]["document"] == expected_doc

        ans_tokens = set(res["answer"].lower().split())
        ctx_tokens = set(combined_retrieved.split())
        faithfulness = len(ans_tokens & ctx_tokens) / max(1, len(ans_tokens))

        hits += int(hit)
        recalls += int(recall_kw)
        citation_correct += int(cite_ok)
        faithful_scores.append(faithfulness)

        details.append(
            {
                "question": q,
                "expected_document": expected_doc,
                "top_retrieved_document": sources[0]["document"] if sources else None,
                "hit": hit,
                "recall_at_5": recall_kw,
                "citation_correct": cite_ok,
                "faithfulness": round(faithfulness, 4),
                "answer": res["answer"],
            }
        )

    n = len(EVAL_QUESTIONS)
    summary = {
        "total_questions": n,
        "retrieval_hit_rate": round(hits / n, 4),
        "recall_at_5": round(recalls / n, 4),
        "answer_faithfulness": round(sum(faithful_scores) / n, 4),
        "citation_correctness": round(citation_correct / n, 4),
        "details": details,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_rag_evaluation(), indent=2))
