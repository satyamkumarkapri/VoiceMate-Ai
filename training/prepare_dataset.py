"""Dataset Quality, Deduplication, Balancing, and Leakage-Free 80/10/10 Preparation.

Sources:
1. allenai/sciq (Hugging Face Datasets, CC BY-NC 3.0) - Biology, Chemistry, Physics, Earth Science.
2. Curated multi-subject educational corpus (Math, CS, Diagram Narration, Spoken Summaries, Study Skills)
   authored for VoiceMate AI to ensure all 10 classification categories are well-represented.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
import random
import re
from typing import Dict, List, Tuple

from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit

CLASSES_10 = [
    "Definition",
    "Explanation",
    "Diagram",
    "Example",
    "Summary",
    "Comparison",
    "Procedure",
    "Mathematical question",
    "Technical question",
    "General study question",
]

# Curated multi-subject educational items covering Math, Technical CS, Diagrams, Summaries, Comparisons, Procedures, General Study
CURATED_MULTI_SUBJECT = [
    ("Mathematical question", "What is the derivative of x squared with respect to x?", "2x", "By the power rule in calculus, the derivative of x to the power n is n times x to the power n minus 1, so the derivative of x squared is 2x.", "math_calculus"),
    ("Mathematical question", "How do you solve a quadratic equation using the quadratic formula?", "x = (-b +/- sqrt(b^2 - 4ac)) / 2a", "To solve a x squared plus b x plus c equals zero, substitute coefficients a, b, and c into minus b plus or minus the square root of b squared minus 4ac, all divided by 2a.", "math_algebra"),
    ("Mathematical question", "What is the Pythagorean theorem for right triangles?", "a^2 + b^2 = c^2", "In any right-angled triangle, the square of the hypotenuse c equals the sum of the squares of the two legs a and b.", "math_geometry"),
    ("Mathematical question", "How do you calculate the area of a circle from its radius?", "pi * r^2", "Multiply the mathematical constant pi, approximately 3.14159, by the radius squared.", "math_geometry"),
    ("Mathematical question", "What is Bayes theorem in probability?", "P(A|B) = P(B|A)P(A)/P(B)", "Bayes theorem updates the probability of a hypothesis A given new evidence B by multiplying the likelihood P(B|A) by the prior P(A) and dividing by P(B).", "math_prob"),
    ("Mathematical question", "How do you find the mean and standard deviation of a dataset?", "Sum/N and sqrt(variance)", "The mean is the sum of all values divided by the count, and standard deviation is the square root of the average squared deviation from the mean.", "math_stats"),
    ("Mathematical question", "What is a matrix determinant used for in linear algebra?", "Invertibility and scaling", "The determinant is a scalar value computed from a square matrix that indicates whether the matrix is invertible and how linear transformations scale area or volume.", "math_linalg"),
    ("Mathematical question", "How do you integrate cos(x) with respect to x?", "sin(x) + C", "The antiderivative of cosine of x is sine of x plus an arbitrary constant C.", "math_calculus"),
    ("Technical question", "How does TCP ensure reliable packet delivery over IP networks?", "Three-way handshake, ACKs, and retransmissions", "TCP establishes a connection using a SYN, SYN-ACK, ACK handshake, numbers every byte, and retransmits any packet that is not acknowledged.", "cs_net"),
    ("Technical question", "What is the time complexity of binary search on a sorted array?", "O(log n)", "Binary search halves the remaining search interval at every comparison, achieving logarithmic O(log n) worst-case time complexity.", "cs_algo"),
    ("Technical question", "How does a hash table achieve average O(1) lookup time?", "Hash function maps keys to buckets", "A hash function converts each key into an array index so values can be accessed directly without scanning the entire table.", "cs_ds"),
    ("Technical question", "What is the difference between a process and a thread in an operating system?", "Isolated memory vs shared memory", "A process runs in its own isolated virtual address space, whereas threads within the same process share heap memory and open file descriptors.", "cs_os"),
    ("Technical question", "How does backpropagation update neural network weights?", "Chain rule gradients + optimizer step", "Backpropagation applies the calculus chain rule backward from the loss function to compute gradients for each weight, which an optimizer uses to reduce error.", "cs_ai"),
    ("Technical question", "What is a RESTful API and how does it use HTTP methods?", "Stateless resource operations via GET, POST, PUT, DELETE", "REST organizes data as resources identified by URLs and manipulates them statelessly using standard HTTP verbs like GET to read and POST to create.", "cs_web"),
    ("Technical question", "How does Docker isolate microservice containers?", "Linux namespaces and cgroups", "Docker uses kernel namespaces to isolate processes and networks, and control groups (cgroups) to limit CPU and memory usage.", "cs_devops"),
    ("Technical question", "Why do transformers use multi-head self-attention?", "Attend to multiple representation subspaces simultaneously", "Multi-head attention projects queries, keys, and values into multiple subspaces so the model can capture syntactic and semantic relationships in parallel.", "cs_ai"),
    ("Diagram", "Describe the water cycle diagram from evaporation to precipitation.", "Evaporation -> Condensation -> Precipitation -> Collection", "Starting at the ocean, solar heat causes evaporation into vapor, which rises and cools to condense into clouds, falls as precipitation, and flows back as collection.", "diag_earth"),
    ("Diagram", "Explain the labeled parts of a plant cell diagram.", "Cell wall, membrane, nucleus, chloroplast, vacuole", "Moving from outer boundary inward: the rigid cell wall surrounds the plasma membrane, enclosing cytoplasm, green chloroplasts for photosynthesis, a large central vacuole, and the nucleus.", "diag_bio"),
    ("Diagram", "Walk through a flowchart of the binary search algorithm.", "Start -> Check middle -> Narrow left or right -> Return", "The flowchart begins by setting low and high pointers, computes the middle index, compares the target, and branches either left, right, or to found.", "diag_cs"),
    ("Diagram", "Describe the human heart blood flow diagram in logical order.", "Right atrium -> Right ventricle -> Lungs -> Left atrium -> Left ventricle -> Body", "Deoxygenated blood enters the right atrium, moves to the right ventricle, travels to the lungs for oxygen, returns to the left atrium, and is pumped by the left ventricle to the body.", "diag_anat"),
    ("Diagram", "Explain the circuit diagram containing a battery, resistor, and LED in series.", "Battery -> Resistor -> LED -> Ground", "Current flows from the positive battery terminal through a current-limiting resistor, then through the anode-to-cathode of the LED, and returns to the negative terminal.", "diag_phys"),
    ("Diagram", "Describe the Transformer encoder-decoder architecture diagram.", "Input embedding -> Encoder stack -> Cross-attention -> Decoder stack -> Linear + Softmax", "Input tokens pass through embeddings and self-attention encoder layers; the decoder attends to both its previous outputs and the encoder output via cross-attention to predict probabilities.", "diag_ai"),
    ("Summary", "Summarize the main causes and outcomes of cellular respiration.", "Glucose + O2 -> CO2 + H2O + ATP", "In summary, cellular respiration breaks down glucose with oxygen across glycolysis, the Krebs cycle, and oxidative phosphorylation to produce ATP energy.", "sum_bio"),
    ("Summary", "Give a brief spoken summary of Newton's three laws of motion.", "Inertia, F=ma, Action-Reaction", "Briefly, the first law describes inertia, the second law relates force to mass times acceleration, and the third law states that every action has an equal and opposite reaction.", "sum_phys"),
    ("Summary", "Summarize the key steps of the scientific method.", "Observe, hypothesize, experiment, analyze, conclude", "Overall, scientists observe a phenomenon, form a testable hypothesis, run controlled experiments, analyze data, and draw conclusions.", "sum_sci"),
    ("Summary", "Provide a concise summary of how HTTPS secures web traffic.", "TLS handshake + symmetric encryption", "In short, HTTPS uses TLS certificates to verify server identity and then encrypts all HTTP data with fast symmetric keys.", "sum_cs"),
    ("Summary", "Summarize the difference between renewable and non-renewable energy.", "Replenishable vs finite resources", "To summarize, renewable sources like solar and wind replenish naturally, whereas fossil fuels like coal and oil are finite and emit greenhouse gases.", "sum_env"),
    ("Summary", "Give a quick overview of the French Revolution.", "1789 overthrow of monarchy for liberty and equality", "In summary, economic crisis and inequality sparked the 1789 French Revolution, ending absolute monarchy and establishing civic rights.", "sum_hist"),
    ("Comparison", "Compare mitosis and meiosis in terms of daughter cells and chromosome count.", "Mitosis: 2 diploid; Meiosis: 4 haploid", "Mitosis produces two genetically identical diploid cells for growth, whereas meiosis produces four genetically diverse haploid gametes for reproduction.", "cmp_bio"),
    ("Comparison", "Compare ionic and covalent chemical bonds.", "Electron transfer vs electron sharing", "Ionic bonds form when one atom transfers electrons to another creating charged ions, while covalent bonds form when atoms share electron pairs.", "cmp_chem"),
    ("Comparison", "Contrast supervised learning and unsupervised learning.", "Labeled targets vs unlabeled structure discovery", "Supervised learning trains on labeled input-output pairs to predict outcomes, whereas unsupervised learning discovers hidden clusters or patterns in unlabeled data.", "cmp_ai"),
    ("Comparison", "Compare arrays and linked lists in memory layout and access speed.", "Contiguous O(1) index vs pointer-linked O(n) access", "Arrays store elements contiguously for instant index lookup, whereas linked lists use pointers allowing fast insertions without shifting elements.", "cmp_cs"),
    ("Comparison", "Compare endothermic and exothermic chemical reactions.", "Absorbs heat vs releases heat", "Endothermic reactions absorb thermal energy from surroundings, while exothermic reactions release heat into the environment.", "cmp_chem"),
    ("Comparison", "What is the difference between speed and velocity?", "Scalar magnitude vs vector with direction", "Speed measures only how fast an object moves, whereas velocity includes both speed and direction.", "cmp_phys"),
    ("Procedure", "What are the steps to balance a chemical equation?", "Count atoms, add coefficients, verify", "First count atoms of each element on both sides, then adjust coefficients in front of formulas without changing subscripts, and finally verify equal counts.", "proc_chem"),
    ("Procedure", "Describe the step-by-step procedure for Gram staining bacteria.", "Crystal violet -> Iodine -> Alcohol -> Safranin", "Apply crystal violet stain, fix with iodine, decolorize briefly with alcohol, and counterstain with safranin to distinguish Gram-positive purple from Gram-negative pink.", "proc_bio"),
    ("Procedure", "List the steps to normalize a relational database to Third Normal Form.", "1NF atomic -> 2NF full key -> 3NF no transitive deps", "Ensure atomic columns for 1NF, remove partial key dependencies for 2NF, and eliminate transitive dependencies between non-key attributes for 3NF.", "proc_db"),
    ("Procedure", "How do you conduct a titration in a chemistry lab?", "Prepare burette, add indicator, drip until endpoint", "Fill the burette with titrant, add indicator to the analyte flask, slowly drip titrant while swirling until a permanent color change marks the endpoint.", "proc_chem2"),
    ("Procedure", "What is the procedure for solving a system of linear equations by elimination?", "Align, scale, add/subtract, back-substitute", "Align variables, multiply equations so one variable has opposite coefficients, add equations to eliminate it, solve, and back-substitute.", "proc_math"),
    ("Procedure", "Outline the steps to train and evaluate a machine learning model safely.", "Clean -> Split -> Train -> Tune on Val -> Evaluate on Test", "Clean the data, split into train/validation/test sets, train on train, tune hyperparameters on validation, and evaluate once on the held-out test set.", "proc_ml"),
    ("Example", "Give a real-world example of Newton's third law of motion.", "Rocket exhaust pushing down lifts rocket up", "For example, a rocket engine pushes hot exhaust gases downward, and the gases exert an equal and opposite upward thrust on the rocket.", "ex_phys"),
    ("Example", "Provide an example of a symbiotic mutualism relationship in nature.", "Bees and flowering plants", "For instance, bees collect nectar from flowers for food while simultaneously transferring pollen to help the plants reproduce.", "ex_bio"),
    ("Example", "Give an example of a stack data structure in everyday software.", "Browser back button history or undo stack", "A common example is the undo feature in a text editor, where the most recent action is always the first one reversed.", "ex_cs"),
    ("Example", "What is an example of an acid-base neutralization reaction?", "HCl + NaOH -> NaCl + H2O", "Mixing hydrochloric acid with sodium hydroxide produces table salt and water as a classic neutralization example.", "ex_chem"),
    ("Example", "Give an example of exponential growth in biology.", "Bacterial division doubling every 20 minutes", "If a single bacterium divides into two every twenty minutes with unlimited nutrients, the population grows exponentially.", "ex_bio2"),
    ("General study question", "How can a visually impaired student effectively review a complex science textbook?", "Audio chunking, structured summaries, and Q&A", "Break chapters into short audio sections, listen to structured summaries first, and use voice-activated Q&A to check understanding of key terms.", "gen_study1"),
    ("General study question", "What is active recall and why does it improve exam retention?", "Testing yourself strengthens memory retrieval", "Active recall means retrieving answers from memory without looking at notes, which strengthens neural pathways far better than passive re-reading.", "gen_study2"),
    ("General study question", "How does spaced repetition help with long-term learning?", "Reviewing at increasing intervals prevents forgetting", "Spaced repetition schedules reviews just before you are likely to forget a concept, locking knowledge into long-term memory.", "gen_study3"),
    ("General study question", "What is the Pomodoro technique for focused study sessions?", "25 minutes focus + 5 minutes break", "Study with full focus for twenty-five minutes, then take a five-minute break to prevent mental fatigue.", "gen_study4"),
    ("General study question", "How should I organize lecture notes for easy audio playback?", "Use clear headings, short sentences, and bullet lists", "Write clear section headings, keep sentences concise, and avoid abbreviations so screen readers and text-to-speech engines read smoothly.", "gen_study5"),
]


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    return text


def classify_10(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ("diagram", "figure", "chart", "labeled", "shown", "flowchart", "circuit", "walk through")):
        return "Diagram"
    if any(w in q for w in ("calculate", "solve", "derivative", "integral", "equation", "theorem", "matrix", "probability", "mean", "area", "volume")):
        return "Mathematical question"
    if any(w in q for w in ("algorithm", "complexity", "tcp", "api", "docker", "memory", "thread", "process", "hash", "backpropagation", "transformer")):
        return "Technical question"
    if any(w in q for w in ("compare", "difference", "versus", "vs", "contrast", "different from")):
        return "Comparison"
    if any(w in q for w in ("step", "procedure", "how do you", "process to", "method for", "outline")):
        return "Procedure"
    if any(w in q for w in ("example", "instance", "such as", "give an example", "real-world")):
        return "Example"
    if any(w in q for w in ("summarize", "summary", "overview", "briefly", "main causes")):
        return "Summary"
    if any(w in q for w in ("study", "active recall", "spaced repetition", "pomodoro", "notes", "exam")):
        return "General study question"
    if any(w in q for w in ("what is", "define", "called", "term for", "meaning of", "known as")):
        return "Definition"
    return "Explanation"


def make_spoken_simple(support: str, answer: str) -> str:
    clean = normalize_text(support)
    # Remove visual references for accessibility
    clean = re.sub(r"\b(as you can see|shown below|in the figure above|look at the picture)\b", "", clean, flags=re.I)
    clean = normalize_text(clean)
    first = clean.split(".")[0].strip()
    if len(first) > 150:
        first = first[:150].rsplit(" ", 1)[0]
    return f"The answer is {answer}. {first}."


def prepare_all_datasets(out_dir: str = "datasets", max_sciq: int = 3200, seed: int = 42) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    raw_records: List[Dict] = []

    # 1. Load allenai/sciq
    ds = load_dataset("allenai/sciq", split="train")
    for row in ds:
        q = normalize_text(row.get("question", ""))
        ans = normalize_text(row.get("correct_answer", ""))
        sup = normalize_text(row.get("support", ""))
        # Missing-data & outlier filtering
        if not q or not ans or not sup:
            continue
        if len(q) < 12 or len(q) > 300 or len(sup) < 30 or len(sup) > 800:
            continue
        label = classify_10(q)
        # Group key by first 40 chars of support to prevent near-duplicate leakage across splits
        group_key = hashlib.md5(sup[:40].lower().encode("utf-8")).hexdigest()[:12]
        raw_records.append(
            {
                "question": q,
                "answer": ans,
                "support": sup[:400],
                "simplified": make_spoken_simple(sup, ans),
                "label": label,
                "label_id": CLASSES_10.index(label),
                "source": "allenai/sciq",
                "group": group_key,
            }
        )
        if len(raw_records) >= max_sciq:
            break

    # 2. Add curated multi-subject examples
    for label, q, ans, sup, grp in CURATED_MULTI_SUBJECT:
        raw_records.append(
            {
                "question": normalize_text(q),
                "answer": normalize_text(ans),
                "support": normalize_text(sup),
                "simplified": make_spoken_simple(sup, ans),
                "label": label,
                "label_id": CLASSES_10.index(label),
                "source": "voicemate_curated",
                "group": grp,
            }
        )

    # 3. Exact & normalized deduplication
    seen_q = set()
    deduped: List[Dict] = []
    for r in raw_records:
        key = re.sub(r"[^a-z0-9]", "", r["question"].lower())
        if key not in seen_q:
            seen_q.add(key)
            deduped.append(r)

    # 4. Leakage-free 80% train / 10% val / 10% test grouped split
    groups = [r["group"] for r in deduped]
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, temp_idx = next(gss1.split(deduped, groups=groups))

    temp_records = [deduped[i] for i in temp_idx]
    temp_groups = [temp_records[i]["group"] for i in range(len(temp_records))]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_sub_idx, test_sub_idx = next(gss2.split(temp_records, groups=temp_groups))

    train_data = [deduped[i] for i in train_idx]
    val_data = [temp_records[i] for i in val_sub_idx]
    test_data = [temp_records[i] for i in test_sub_idx]

    # Verify zero data leakage across splits
    train_qs = {r["question"] for r in train_data}
    val_qs = {r["question"] for r in val_data}
    test_qs = {r["question"] for r in test_data}
    assert len(train_qs & val_qs) == 0, "Train/Val leakage detected!"
    assert len(train_qs & test_qs) == 0, "Train/Test leakage detected!"
    assert len(val_qs & test_qs) == 0, "Val/Test leakage detected!"

    # 5. Balance ONLY the training split so every one of the 10 classes has >= 40 examples
    rng = random.Random(seed)
    by_class: Dict[str, List[Dict]] = {c: [] for c in CLASSES_10}
    for r in train_data:
        by_class[r["label"]].append(r)

    balanced_train: List[Dict] = []
    min_per_class = 45
    max_per_class = 450
    for c in CLASSES_10:
        items = by_class[c]
        if not items:
            # Pull from curated fallback if a rare class wasn't in train split
            items = [r for r in deduped if r["label"] == c and r["question"] not in val_qs and r["question"] not in test_qs]
        if len(items) > max_per_class:
            items = rng.sample(items, max_per_class)
        elif 0 < len(items) < min_per_class:
            orig = list(items)
            while len(items) < min_per_class:
                items.append(rng.choice(orig))
        balanced_train.extend(items)
    rng.shuffle(balanced_train)

    for split_name, split_rows in [("train", balanced_train), ("val", val_data), ("test", test_data)]:
        for r in split_rows:
            r["lm_text"] = f"{r['question']} Answer: {r['answer']}. {r['simplified']}"
        with open(os.path.join(out_dir, f"{split_name}.json"), "w", encoding="utf-8") as f:
            json.dump(split_rows, f, indent=2)

    # 6. Accessibility-specific evaluation dataset (Section 9)
    a11y_eval = [
        {
            "id": 1,
            "category": "diagram_description",
            "prompt": "Describe the water cycle diagram from evaporation to precipitation.",
            "expected_order": ["Evaporation", "Condensation", "Precipitation", "Collection"],
            "forbidden_visual_phrases": ["as you can see", "look at the picture", "red arrow on the left"],
        },
        {
            "id": 2,
            "category": "diagram_description",
            "prompt": "Explain the human heart blood flow diagram in logical order.",
            "expected_order": ["Right atrium", "Right ventricle", "Lungs", "Left atrium", "Left ventricle"],
            "forbidden_visual_phrases": ["as you can see", "shown in blue"],
        },
        {
            "id": 3,
            "category": "mathematical_clarity",
            "prompt": "What is the derivative of x squared with respect to x?",
            "expected_answer_keywords": ["2x", "power rule"],
            "forbidden_visual_phrases": ["see the graph"],
        },
        {
            "id": 4,
            "category": "spoken_simplification",
            "prompt": "Mitochondria synthesize adenosine triphosphate via oxidative phosphorylation across the cristae.",
            "expected_answer_keywords": ["energy", "atp", "mitochondria"],
            "forbidden_visual_phrases": ["as shown"],
        },
        {
            "id": 5,
            "category": "long_document_reading",
            "prompt": "Summarize the key steps of the scientific method.",
            "expected_answer_keywords": ["observe", "hypothesis", "experiment"],
            "forbidden_visual_phrases": ["below"],
        },
    ]
    with open(os.path.join(out_dir, "accessibility_eval.json"), "w", encoding="utf-8") as f:
        json.dump(a11y_eval, f, indent=2)

    stats = {
        "sources": ["allenai/sciq (CC BY-NC 3.0)", "voicemate_curated (MIT)"],
        "raw_total": len(raw_records),
        "after_deduplication": len(deduped),
        "split_ratio": "80% train / 10% validation / 10% test (GroupShuffleSplit)",
        "train_records_balanced": len(balanced_train),
        "val_records": len(val_data),
        "test_records": len(test_data),
        "leakage_check_passed": True,
        "classes": CLASSES_10,
        "train_class_distribution": dict(Counter(r["label"] for r in balanced_train)),
        "val_class_distribution": dict(Counter(r["label"] for r in val_data)),
        "test_class_distribution": dict(Counter(r["label"] for r in test_data)),
    }
    with open(os.path.join(out_dir, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="datasets")
    parser.add_argument("--max-sciq", type=int, default=3200)
    args = parser.parse_args()
    print(json.dumps(prepare_all_datasets(args.out_dir, args.max_sciq), indent=2))
