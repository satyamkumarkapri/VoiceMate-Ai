"""Phase 2: Multi-Domain Dataset Expansion Pipeline.

Downloads only required, bounded subsets of legally usable open-source datasets,
cleans/deduplicates/normalizes text, and stores separate domain-specific datasets under datasets/.
"""
import hashlib
import json
import os
import re
import wave
from typing import Dict, List

from datasets import load_dataset
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from training.prepare_dataset import CLASSES_10, CURATED_MULTI_SUBJECT, classify_10, make_spoken_simple, normalize_text


def _save_json(data, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _save_wav(path: str, array: np.ndarray, sr: int = 16000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pcm = np.clip(array, -1.0, 1.0)
    pcm16 = (pcm * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def expand_all_datasets() -> Dict:
    catalog = {"version": "2.0", "datasets": {}}

    # 1. SciQ (cached) + SQuAD (cached) + GSM8K (Math) + Curated -> Classification, QA, Explanation, Simplification
    sciq = load_dataset("allenai/sciq", split="train")
    squad = load_dataset("rajpurkar/squad", split="train[:1500]")
    gsm8k = load_dataset("openai/gsm8k", "main", split="train[:600]")

    qa_records: List[Dict] = []
    cls_records: List[Dict] = []
    exp_records: List[Dict] = []
    simp_records: List[Dict] = []

    seen_q = set()

    def _add_record(q: str, ans: str, ctx: str, label: str, source: str):
        q = normalize_text(q)
        ans = normalize_text(ans)
        ctx = normalize_text(ctx)
        if not q or not ans or not ctx or len(q) < 10 or len(ctx) < 20:
            return
        key = re.sub(r"[^a-z0-9]", "", q.lower())
        if key in seen_q:
            return
        seen_q.add(key)
        grp = hashlib.md5(ctx[:40].lower().encode("utf-8")).hexdigest()[:12]
        simple = make_spoken_simple(ctx, ans)
        cls_records.append({"question": q, "label": label, "label_id": CLASSES_10.index(label), "source": source, "group": grp})
        qa_records.append({"question": q, "answer": ans, "context": ctx[:500], "source": source, "group": grp})
        exp_records.append({"lm_text": f"{q} Answer: {ans}. {simple}", "source": source, "group": grp})
        simp_records.append({"support": ctx[:400], "simplified": simple, "source": source, "group": grp})

    for i, row in enumerate(sciq):
        if i >= 3200:
            break
        q = row.get("question", "")
        _add_record(q, row.get("correct_answer", ""), row.get("support", ""), classify_10(q), "allenai/sciq")

    for row in squad:
        answers = row.get("answers", {}).get("text", [])
        ans = answers[0] if answers else ""
        q = row.get("question", "")
        _add_record(q, ans, row.get("context", ""), classify_10(q), "rajpurkar/squad")

    for row in gsm8k:
        q = row.get("question", "")
        ans_raw = row.get("answer", "")
        final_ans = ans_raw.split("####")[-1].strip() if "####" in ans_raw else ans_raw[:80]
        steps = ans_raw.split("####")[0].strip()
        _add_record(q, final_ans, steps, "Mathematical question", "openai/gsm8k")

    for label, q, ans, sup, grp in CURATED_MULTI_SUBJECT:
        _add_record(q, ans, sup, label, "voicemate_curated")

    # 80/10/10 leakage-free grouped splits for classification, explanation_generation, text_simplification
    def _split_80_10_10(rows: List[Dict]):
        groups = [r["group"] for r in rows]
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        tr_idx, tmp_idx = next(gss1.split(rows, groups=groups))
        tmp = [rows[i] for i in tmp_idx]
        tmp_g = [r["group"] for r in tmp]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
        va_idx, te_idx = next(gss2.split(tmp, groups=tmp_g))
        return [rows[i] for i in tr_idx], [tmp[i] for i in va_idx], [tmp[i] for i in te_idx]

    c_tr, c_va, c_te = _split_80_10_10(cls_records)
    _save_json(c_tr, "datasets/classification/train.json")
    _save_json(c_va, "datasets/classification/val.json")
    _save_json(c_te, "datasets/classification/test.json")

    e_tr, e_va, e_te = _split_80_10_10(exp_records)
    _save_json(e_tr, "datasets/explanation_generation/train.json")
    _save_json(e_va, "datasets/explanation_generation/val.json")
    _save_json(e_te, "datasets/explanation_generation/test.json")

    s_tr, s_va, s_te = _split_80_10_10(simp_records)
    _save_json(s_tr, "datasets/text_simplification/train.json")
    _save_json(s_va, "datasets/text_simplification/val.json")
    _save_json(s_te, "datasets/text_simplification/test.json")

    _save_json(qa_records, "datasets/question_answering/qa_pairs.json")

    catalog["datasets"]["classification"] = {"total": len(cls_records), "train": len(c_tr), "val": len(c_va), "test": len(c_te), "sources": ["allenai/sciq", "rajpurkar/squad", "openai/gsm8k", "voicemate_curated"]}
    catalog["datasets"]["question_answering"] = {"total": len(qa_records)}
    catalog["datasets"]["explanation_generation"] = {"total": len(exp_records), "train": len(e_tr), "val": len(e_va), "test": len(e_te)}
    catalog["datasets"]["text_simplification"] = {"total": len(simp_records), "train": len(s_tr), "val": len(s_va), "test": len(s_te)}

    # 2. Diagram Understanding via streaming (AI2D & ChartQA - small 25-sample subsets)
    diag_meta = []
    os.makedirs("datasets/diagram_understanding/images", exist_ok=True)
    for ds_name, split_name, limit in [("lmms-lab/ai2d", "test", 20), ("HuggingFaceM4/ChartQA", "test", 10)]:
        try:
            stream = load_dataset(ds_name, split=split_name, streaming=True)
            count = 0
            for row in stream:
                img = row.get("image")
                if img is None:
                    continue
                fname = f"{ds_name.split('/')[-1].lower()}_{count}.png"
                img.convert("RGB").save(os.path.join("datasets/diagram_understanding/images", fname))
                diag_meta.append(
                    {
                        "source": ds_name,
                        "image_file": fname,
                        "question": row.get("question") or row.get("query") or "Describe this diagram.",
                        "answer": str(row.get("answer") or row.get("label") or ""),
                    }
                )
                count += 1
                if count >= limit:
                    break
        except Exception as exc:
            diag_meta.append({"source": ds_name, "error": str(exc)})
    _save_json(diag_meta, "datasets/diagram_understanding/samples.json")
    catalog["datasets"]["diagram_understanding"] = {"total": len([d for d in diag_meta if "image_file" in d])}

    # 3. Speech Processing via LibriSpeech Dummy (20 real speech WAVs + transcripts)
    speech_meta = []
    os.makedirs("datasets/speech/audio", exist_ok=True)
    try:
        import subprocess
        import tempfile
        import imageio_ffmpeg
        from datasets import Audio

        ls = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation[:20]")
        ls = ls.cast_column("audio", Audio(decode=False))
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        for i, row in enumerate(ls):
            raw_bytes = row["audio"]["bytes"]
            fname = f"librispeech_{i}.wav"
            out_wav = os.path.join("datasets/speech/audio", fname)
            with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as tf:
                tf.write(raw_bytes)
                tmp_flac = tf.name
            try:
                subprocess.run(
                    [ffmpeg_exe, "-y", "-i", tmp_flac, "-ar", "16000", "-ac", "1", out_wav],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                speech_meta.append({"id": i, "file": fname, "transcript": row["text"], "source": "hf-internal-testing/librispeech_asr_dummy"})
            finally:
                if os.path.exists(tmp_flac):
                    os.remove(tmp_flac)
    except Exception as exc:
        speech_meta.append({"error": str(exc)})
    _save_json(speech_meta, "datasets/speech/samples.json")
    catalog["datasets"]["speech"] = {"total": len([s for s in speech_meta if "file" in s])}

    _save_json(catalog, "datasets/dataset_catalog.json")
    return catalog


if __name__ == "__main__":
    print(json.dumps(expand_all_datasets(), indent=2))
