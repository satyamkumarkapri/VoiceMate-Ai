#!/usr/bin/env python3
"""Config-driven Dataset Expansion, Preprocessing, Validation & Manifest Generator."""
import hashlib
import json
import os
import re
import subprocess
import tempfile
from typing import Dict, List

from datasets import Audio, load_dataset
import imageio_ffmpeg
from sklearn.model_selection import GroupShuffleSplit
import yaml

from training.prepare_dataset import CLASSES_10, CURATED_MULTI_SUBJECT, classify_10, make_spoken_simple, normalize_text


def _save_json(data, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _split_80_10_10(rows: List[Dict], seed: int = 42):
    groups = [r["group"] for r in rows]
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tr_idx, tmp_idx = next(gss1.split(rows, groups=groups))
    tmp = [rows[i] for i in tmp_idx]
    tmp_g = [r["group"] for r in tmp]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_idx, te_idx = next(gss2.split(tmp, groups=tmp_g))
    return [rows[i] for i in tr_idx], [tmp[i] for i in va_idx], [tmp[i] for i in te_idx]


def preprocess_module1_multimodal(cfg: Dict) -> Dict:
    """Separate pipelines for Image (AI2D, ChartQA, DocVQA) and Audio (LibriSpeech)."""
    img_dir = os.path.join(cfg["processed_dir"], "diagram_understanding", "images")
    os.makedirs(img_dir, exist_ok=True)
    diag_records = []

    for ds_name, cfg_name, split_name, limit in [
        ("lmms-lab/ai2d", None, "test", cfg["subsets"]["ai2d_limit"]),
        ("HuggingFaceM4/ChartQA", None, "test", cfg["subsets"]["chartqa_limit"]),
        ("lmms-lab/DocVQA", "DocVQA", "validation", cfg["subsets"]["docvqa_limit"]),
    ]:
        try:
            stream = (
                load_dataset(ds_name, cfg_name, split=split_name, streaming=True)
                if cfg_name
                else load_dataset(ds_name, split=split_name, streaming=True)
            )
            cnt = 0
            for row in stream:
                img = row.get("image")
                if img is None:
                    continue
                fname = f"{ds_name.split('/')[-1].lower()}_{cnt}.png"
                img.convert("RGB").save(os.path.join(img_dir, fname))
                diag_records.append(
                    {
                        "source": ds_name,
                        "image_file": fname,
                        "question": normalize_text(str(row.get("question") or row.get("query") or "Describe this image.")),
                        "answer": normalize_text(str(row.get("answer") or row.get("answers") or row.get("label") or "")),
                    }
                )
                cnt += 1
                if cnt >= limit:
                    break
        except Exception as exc:
            diag_records.append({"source": ds_name, "error": str(exc)})

    _save_json(diag_records, os.path.join(cfg["processed_dir"], "diagram_understanding", "samples.json"))

    # Audio pipeline (LibriSpeech)
    wav_dir = os.path.join(cfg["processed_dir"], "speech", "audio")
    os.makedirs(wav_dir, exist_ok=True)
    speech_records = []
    try:
        ls = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation").cast_column(
            "audio", Audio(decode=False)
        )
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        for i, row in enumerate(ls):
            if i >= cfg["subsets"]["librispeech_limit"]:
                break
            fname = f"librispeech_{i}.wav"
            out_wav = os.path.join(wav_dir, fname)
            with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as tf:
                tf.write(row["audio"]["bytes"])
                tmp = tf.name
            try:
                subprocess.run(
                    [ffmpeg_exe, "-y", "-i", tmp, "-ar", "16000", "-ac", "1", out_wav],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                speech_records.append(
                    {"id": i, "file": fname, "transcript": normalize_text(row["text"]), "source": "hf-internal-testing/librispeech_asr_dummy"}
                )
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
    except Exception as exc:
        speech_records.append({"error": str(exc)})

    _save_json(speech_records, os.path.join(cfg["processed_dir"], "speech", "samples.json"))
    return {
        "diagram_images_valid": len([d for d in diag_records if "image_file" in d]),
        "speech_wavs_valid": len([s for s in speech_records if "file" in s]),
    }


def preprocess_module2_transformers(cfg: Dict) -> Dict:
    """Separate task-aligned datasets for Encoder, Decoder, and Encoder-Decoder."""
    seed = cfg["seed"]
    sciq = load_dataset("allenai/sciq", split="train")
    squad = load_dataset("rajpurkar/squad", split=f"train[:{cfg['subsets']['squad_limit']}]")
    gsm8k = load_dataset("openai/gsm8k", "main", split=f"train[:{cfg['subsets']['gsm8k_limit']}]")

    cls_rows, exp_rows, simp_rows = [], [], []
    seen = set()

    def _add(q: str, ans: str, ctx: str, label: str, source: str, include_gen: bool = True):
        q, ans, ctx = normalize_text(q), normalize_text(ans), normalize_text(ctx)
        if not q or not ctx or len(q) < 10 or len(ctx) < 20:
            return
        key = re.sub(r"[^a-z0-9]", "", q.lower())
        if key in seen:
            return
        seen.add(key)
        grp = hashlib.md5(ctx[:40].lower().encode("utf-8")).hexdigest()[:12]
        cls_rows.append({"question": q, "label": label, "label_id": CLASSES_10.index(label), "source": source, "group": grp})
        if include_gen and ans:
            simple = make_spoken_simple(ctx, ans)
            exp_rows.append({"lm_text": f"{q} Answer: {ans}. {simple}", "source": source, "group": grp})
            simp_rows.append({"support": ctx[:400], "simplified": simple, "source": source, "group": grp})

    for i, r in enumerate(sciq):
        if i >= cfg["subsets"]["sciq_limit"]:
            break
        _add(r.get("question", ""), r.get("correct_answer", ""), r.get("support", ""), classify_10(r.get("question", "")), "allenai/sciq")

    for r in squad:
        ans = (r.get("answers", {}).get("text") or [""])[0]
        _add(r.get("question", ""), ans, r.get("context", ""), classify_10(r.get("question", "")), "rajpurkar/squad")

    for r in gsm8k:
        ans_raw = r.get("answer", "")
        final_ans = ans_raw.split("####")[-1].strip() if "####" in ans_raw else ans_raw[:60]
        steps = ans_raw.split("####")[0].strip()
        _add(r.get("question", ""), final_ans, steps, "Mathematical question", "openai/gsm8k")

    # AG News Sci/Tech subset (label == 3) for Technical question classification only (not mixed into QA/simplification)
    try:
        ag = load_dataset("fancyzhx/ag_news", split="train", streaming=True)
        ag_cnt = 0
        for r in ag:
            if r.get("label") == 3:  # Sci/Tech
                txt = normalize_text(r.get("text", ""))[:180]
                _add(f"Explain the technical topic: {txt}", "", txt, "Technical question", "fancyzhx/ag_news", include_gen=False)
                ag_cnt += 1
                if ag_cnt >= cfg["subsets"]["ag_news_limit"]:
                    break
    except Exception:
        pass

    for label, q, ans, sup, grp in CURATED_MULTI_SUBJECT:
        _add(q, ans, sup, label, "voicemate_curated")

    c_tr, c_va, c_te = _split_80_10_10(cls_rows, seed)
    e_tr, e_va, e_te = _split_80_10_10(exp_rows, seed)
    s_tr, s_va, s_te = _split_80_10_10(simp_rows, seed)

    for name, tr, va, te in [
        ("classification", c_tr, c_va, c_te),
        ("explanation_generation", e_tr, e_va, e_te),
        ("text_simplification", s_tr, s_va, s_te),
    ]:
        base = os.path.join(cfg["processed_dir"], name)
        _save_json(tr, os.path.join(base, "train.json"))
        _save_json(va, os.path.join(base, "val.json"))
        _save_json(te, os.path.join(base, "test.json"))

    return {
        "classification": {"total": len(cls_rows), "train": len(c_tr), "val": len(c_va), "test": len(c_te)},
        "explanation_generation": {"total": len(exp_rows), "train": len(e_tr), "val": len(e_va), "test": len(e_te)},
        "text_simplification": {"total": len(simp_rows), "train": len(s_tr), "val": len(s_va), "test": len(s_te)},
    }


def preprocess_module3_rag(cfg: Dict) -> Dict:
    """Download MS MARCO v1.1 validation subset for RAG retrieval evaluation."""
    rag_items = []
    seen_q = set()
    try:
        ms = load_dataset("microsoft/ms_marco", "v1.1", split="validation", streaming=True)
        for row in ms:
            q = normalize_text(row.get("query", ""))
            passages = row.get("passages", {}).get("passage_text", [])
            is_selected = row.get("passages", {}).get("is_selected", [])
            if not q or not passages or q in seen_q:
                continue
            seen_q.add(q)
            selected_idx = [i for i, flag in enumerate(is_selected) if flag == 1]
            if not selected_idx:
                continue
            rag_items.append(
                {
                    "query": q,
                    "relevant_passage": normalize_text(passages[selected_idx[0]]),
                    "all_passages": [normalize_text(p) for p in passages[:5]],
                    "source": "microsoft/ms_marco_v1.1",
                }
            )
            if len(rag_items) >= cfg["subsets"]["ms_marco_limit"]:
                break
    except Exception as exc:
        rag_items.append({"error": str(exc)})

    _save_json(rag_items, os.path.join(cfg["processed_dir"], "rag_ms_marco", "samples.json"))
    return {"ms_marco_queries": len([r for r in rag_items if "query" in r])}


def preprocess_module4_offline(cfg: Dict) -> Dict:
    """Build accessibility-focused instruction dataset covering all 6 learning tasks."""
    simp_train = json.load(open(os.path.join(cfg["processed_dir"], "text_simplification", "train.json")))
    simp_test = json.load(open(os.path.join(cfg["processed_dir"], "text_simplification", "test.json")))

    curated_a11y_instructions = [
        {"task": "explain_diagram", "instruction": "Explain this diagram in simple language: Battery -> Resistor -> LED -> Ground.", "output": "Current leaves the battery positive terminal, passes through a resistor that limits current, lights the LED, and returns to ground."},
        {"task": "read_notes_aloud", "instruction": "Prepare these biology notes for spoken reading: ATP = energy currency; Mito = powerhouse.", "output": "Adenosine triphosphate, or ATP, is the energy currency of the cell, produced inside the mitochondria."},
        {"task": "summarize_document", "instruction": "Summarize this long passage simply: Photosynthesis converts sunlight, carbon dioxide, and water into glucose and oxygen in plant chloroplasts.", "output": "Plants use sunlight, water, and carbon dioxide inside chloroplasts to make sugar and oxygen."},
        {"task": "answer_from_source", "instruction": "Answer from source: Source says Ohm's law is V = I * R. Question: What is voltage?", "output": "According to the source, voltage equals current multiplied by resistance."},
        {"task": "beginner_conversion", "instruction": "Convert into beginner-friendly words: Backpropagation propagates partial derivatives via the chain rule.", "output": "Backpropagation works backward through a neural network to measure each weight's error so the model can improve."},
        {"task": "step_by_step", "instruction": "Give structured step-by-step learning instructions for binary search.", "output": "Step 1: Sort the list. Step 2: Check the middle item. Step 3: Narrow to the left or right half until found."},
    ]

    train_items = curated_a11y_instructions + [
        {"task": "beginner_conversion", "instruction": f"Simplify for a visually impaired student: {r['support']}", "output": r["simplified"]}
        for r in simp_train[:100]
    ]
    heldout_items = [
        {"id": i + 1, "support": r["support"], "simplified": r["simplified"]}
        for i, r in enumerate(simp_test[:25])
    ]
    base = os.path.join(cfg["processed_dir"], "offline_instructions")
    _save_json(train_items, os.path.join(base, "train.json"))
    _save_json(heldout_items, os.path.join(base, "heldout.json"))
    return {"train_instructions": len(train_items), "heldout_instructions": len(heldout_items)}


def main():
    with open("training/configs/datasets.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    manifest = {
        "version": "3.0",
        "licences": {
            "allenai/sciq": "CC BY-NC 3.0",
            "rajpurkar/squad": "CC BY-SA 4.0",
            "openai/gsm8k": "MIT",
            "fancyzhx/ag_news": "Academic / Research",
            "lmms-lab/ai2d": "Research",
            "HuggingFaceM4/ChartQA": "GPL-3.0",
            "lmms-lab/DocVQA": "Research",
            "hf-internal-testing/librispeech_asr_dummy": "CC BY 4.0",
            "microsoft/ms_marco": "Research / Non-Commercial",
        },
        "module1": preprocess_module1_multimodal(cfg),
        "module2": preprocess_module2_transformers(cfg),
        "module3": preprocess_module3_rag(cfg),
        "module4": preprocess_module4_offline(cfg),
    }
    _save_json(manifest, os.path.join(cfg["manifests_dir"], "dataset_manifest.json"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
