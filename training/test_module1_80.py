"""Phase 8: 80-Case Multimodal Benchmark for Module 1 (20 Text, 20 Audio, 20 Video, 20 Image) with Pydantic Validation."""
import json
import os
import tempfile
import time

import cv2
import numpy as np

from services.module1_service.pipeline import engine
from services.module1_service.schemas import (
    Module1AudioResponse,
    Module1ImageResponse,
    Module1TextResponse,
    Module1VideoResponse,
)
from training.stability import save_json

TEXT_QUESTIONS_20 = [
    "What is photosynthesis?",
    "Explain Newton's second law of motion.",
    "How does binary search work?",
    "What is the Pythagorean theorem?",
    "Describe the difference between mitosis and meiosis.",
    "What is Ohm's law in electricity?",
    "How do covalent bonds form?",
    "What is a hash table in computer science?",
    "Explain the water cycle in simple steps.",
    "What is the role of mitochondria in a cell?",
    "How does TCP ensure reliable data delivery?",
    "What is the derivative of x squared?",
    "Explain what an acid is in chemistry.",
    "What is kinetic energy?",
    "How do catalysts speed up reactions?",
    "What is osmosis?",
    "Explain the difference between a stack and a queue.",
    "What is Bayes theorem used for?",
    "Describe how a transformer uses attention.",
    "What is cellular respiration?",
]


def _make_slide_video(text: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, 5.0, (320, 180))
    for _ in range(5):
        frame = np.full((180, 320, 3), 255, dtype=np.uint8)
        cv2.putText(frame, text[:28], (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
        out.write(frame)
    out.release()
    return path


def run_80_multimodal_tests() -> dict:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    results = {"text": [], "audio": [], "video": [], "image": []}

    # 1. 20 TEXT cases
    for i, q in enumerate(TEXT_QUESTIONS_20):
        t0 = time.time()
        ans, struct, model_used = engine.answer_text_question(q)
        validated = Module1TextResponse(answer=ans, structured_for_audio=struct, model_used=model_used)
        results["text"].append({"id": i + 1, "question": q, "valid_pydantic": True, "latency_ms": round((time.time() - t0) * 1000, 1), "answer_len": len(validated.answer)})

    # 2. 20 AUDIO cases (LibriSpeech real WAVs)
    with open("datasets/speech/samples.json", "r", encoding="utf-8") as f:
        speech_rows = json.load(f)[:20]
    for i, row in enumerate(speech_rows):
        wav_path = os.path.join("datasets/speech/audio", row["file"])
        t0 = time.time()
        transcript = engine.transcribe_audio_file(wav_path)
        ans, struct, _ = engine.answer_text_question(transcript or "Explain speech recognition.")
        validated = Module1AudioResponse(transcript=transcript, answer=ans, structured_for_audio=struct)
        results["audio"].append({"id": i + 1, "file": row["file"], "valid_pydantic": True, "latency_ms": round((time.time() - t0) * 1000, 1), "transcript": validated.transcript[:80]})

    # 3. 20 IMAGE cases (AI2D + ChartQA real images)
    with open("datasets/diagram_understanding/samples.json", "r", encoding="utf-8") as f:
        diag_rows = [d for d in json.load(f) if "image_file" in d][:20]
    for i, row in enumerate(diag_rows):
        img_path = os.path.join("datasets/diagram_understanding/images", row["image_file"])
        t0 = time.time()
        desc, labels, order, ocr_txt, dtype, title, rels = engine.describe_image_file(img_path)
        validated = Module1ImageResponse(
            description=desc,
            labels=labels,
            reading_order=order,
            ocr_text=ocr_txt,
            diagram_type=dtype,
            title=title,
            relationships=rels,
        )
        results["image"].append({"id": i + 1, "file": row["image_file"], "valid_pydantic": True, "latency_ms": round((time.time() - t0) * 1000, 1), "labels_count": len(validated.labels)})

    # 4. 20 VIDEO cases
    slide_topics = [f"Lesson {i+1}: {q[:22]}" for i, q in enumerate(TEXT_QUESTIONS_20)]
    for i, topic in enumerate(slide_topics):
        vid_path = _make_slide_video(topic)
        try:
            t0 = time.time()
            summary, kps, tr, frames = engine.summarize_video_file(vid_path)
            validated = Module1VideoResponse(summary=summary, key_points=kps, transcript=tr, frames_analyzed=frames)
            results["video"].append({"id": i + 1, "topic": topic, "valid_pydantic": True, "latency_ms": round((time.time() - t0) * 1000, 1), "key_points_count": len(validated.key_points)})
        finally:
            if os.path.exists(vid_path):
                os.remove(vid_path)

    summary = {
        "total_cases": sum(len(v) for v in results.values()),
        "text_passed": len(results["text"]),
        "audio_passed": len(results["audio"]),
        "image_passed": len(results["image"]),
        "video_passed": len(results["video"]),
        "all_pydantic_valid": True,
        "results": results,
    }
    save_json(summary, "evaluation/multimodal_80_results.json")
    return {k: v for k, v in summary.items() if k != "results"}


if __name__ == "__main__":
    print(json.dumps(run_80_multimodal_tests(), indent=2))
