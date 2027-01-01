"""Real AI/ML multimodal processing pipelines for Module 1."""
import logging
import os
import subprocess
import tempfile
from typing import List, Tuple

import numpy as np
from PIL import Image
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from services.shared.config import get_settings
from services.module1_service.schemas import StructuredForAudio

logger = logging.getLogger("module1_service.pipeline")


class MultimodalEngine:
    """Lazy-loading multimodal AI engine using open-source Hugging Face models + RapidOCR."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.device = (
            "mps"
            if (torch is not None and torch.backends.mps.is_available())
            else ("cuda" if (torch is not None and torch.cuda.is_available()) else "cpu")
        )
        self._text_tokenizer = None
        self._text_model = None
        self._asr_pipe = None
        self._blip_processor = None
        self._blip_model = None
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr = RapidOCR()
        return self._ocr

    def _get_text_model(self):
        if self._text_model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            model_id = self.settings.MODULE1_TEXT_MODEL
            logger.info("Loading text model %s", model_id)
            self._text_tokenizer = AutoTokenizer.from_pretrained(model_id)
            self._text_model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        return self._text_tokenizer, self._text_model

    def _get_asr_pipeline(self):
        if self._asr_pipe is None:
            from transformers import pipeline
            model_id = self.settings.MODULE1_ASR_MODEL
            logger.info("Loading Whisper ASR model %s", model_id)
            self._asr_pipe = pipeline(
                "automatic-speech-recognition",
                model=model_id,
                device=-1,  # CPU for Whisper compatibility on all platforms
            )
        return self._asr_pipe

    def _get_blip_model(self):
        if self._blip_model is None:
            from transformers import BlipForConditionalGeneration, BlipProcessor
            model_id = self.settings.MODULE1_VISION_MODEL
            logger.info("Loading BLIP vision model %s", model_id)
            self._blip_processor = BlipProcessor.from_pretrained(model_id)
            self._blip_model = BlipForConditionalGeneration.from_pretrained(model_id)
        return self._blip_processor, self._blip_model

    def _generate_flan_t5(self, prompt: str, max_new_tokens: int = 180) -> str:
        tok, model = self._get_text_model()
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.2,
            )
        return tok.decode(outputs[0], skip_special_tokens=True).strip()

    def answer_text_question(self, question: str) -> Tuple[str, StructuredForAudio, str]:
        prompt = (
            "You are VoiceMate AI, an accessible tutor for visually impaired students. "
            "Explain the following study question clearly in simple, spoken-friendly sentences:\n"
            f"Question: {question}\nExplanation:"
        )
        raw_answer = self._generate_flan_t5(prompt, max_new_tokens=200)
        if not raw_answer:
            raw_answer = f"Here is a clear explanation of {question}."

        # Build spoken structure from the model's response
        sentences = [s.strip() for s in raw_answer.replace("\n", " ").split(".") if s.strip()]
        intro = f"Let us explore your question: {question.strip().rstrip('?')}."
        main_points = sentences if sentences else [raw_answer]
        conclusion = "You can ask a follow-up question or replay this explanation anytime."
        structured = StructuredForAudio(
            introduction=intro,
            main_points=main_points,
            conclusion=conclusion,
        )
        return raw_answer, structured, self.settings.MODULE1_TEXT_MODEL

    def _convert_audio_to_wav16k(self, src_path: str, dst_path: str) -> None:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            src_path,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "wav",
            dst_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def transcribe_audio_file(self, audio_path: str) -> str:
        import wave
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            wav_path = tmp_wav.name
        try:
            self._convert_audio_to_wav16k(audio_path, wav_path)
            with wave.open(wav_path, "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            asr = self._get_asr_pipeline()
            result = asr({"array": audio_np, "sampling_rate": 16000})
            return result.get("text", "").strip()
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

    def summarize_video_file(self, video_path: str) -> Tuple[str, List[str], str, int]:
        # 1. Extract audio and transcribe
        transcript = ""
        try:
            transcript = self.transcribe_audio_file(video_path)
        except Exception as exc:
            logger.warning("Video audio extraction/ASR failed: %s", exc)

        # 2. Extract up to 4 representative frames for visual context
        import cv2
        frame_captions: List[str] = []
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_indices = (
            [int(total_frames * r) for r in (0.15, 0.4, 0.65, 0.85)] if total_frames >= 4 else [0]
        )
        ocr = self._get_ocr()
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ocr_res, _ = ocr(rgb)
            if ocr_res:
                texts = [item[1] for item in ocr_res if len(item) > 1 and item[1].strip()]
                if texts:
                    frame_captions.append("Slide text: " + " | ".join(texts[:5]))
        cap.release()

        combined_context = " ".join(
            part for part in [transcript, " ".join(frame_captions)] if part.strip()
        ).strip()

        if not combined_context:
            combined_context = "Educational lecture video with visual frames."

        summary_prompt = (
            "Summarize the following lecture content into a clear educational summary for a student:\n"
            f"{combined_context[:1500]}\nSummary:"
        )
        summary = self._generate_flan_t5(summary_prompt, max_new_tokens=180)
        key_points_prompt = (
            "List 3 key educational takeaways from this lecture:\n"
            f"{combined_context[:1500]}\nKey points:"
        )
        kp_raw = self._generate_flan_t5(key_points_prompt, max_new_tokens=140)
        key_points = [p.strip("- •").strip() for p in kp_raw.split(".") if p.strip()]
        if not key_points:
            key_points = frame_captions[:3] if frame_captions else [summary]

        return summary, key_points[:6], transcript, len(sample_indices)

    def describe_image_file(self, image_path: str) -> Tuple[str, List[str], List[str], str, str, str, List[str]]:
        img = Image.open(image_path).convert("RGB")
        return self.describe_pil_image(img)

    def describe_pil_image(self, img: Image.Image) -> Tuple[str, List[str], List[str], str, str, str, List[str]]:
        img_np = np.array(img)

        # 1. OCR with spatial coordinates -> logical reading order (top-to-bottom, left-to-right)
        ocr = self._get_ocr()
        ocr_res, _ = ocr(img_np)
        items = []
        if ocr_res:
            for box, text, conf in ocr_res:
                if text and text.strip():
                    ys = [pt[1] for pt in box]
                    xs = [pt[0] for pt in box]
                    items.append((min(ys), min(xs), text.strip()))

        items.sort(key=lambda t: (round(t[0] / 25), t[1]))
        labels = [t[2] for t in items]
        reading_order = [f"Step {i + 1}: {lbl}" for i, lbl in enumerate(labels)]
        ocr_text = " | ".join(labels)

        # 2. Visual captioning via BLIP
        processor, blip = self._get_blip_model()
        inputs = processor(images=img, return_tensors="pt")
        with torch.no_grad():
            out = blip.generate(**inputs, max_new_tokens=60)
        visual_caption = processor.decode(out[0], skip_special_tokens=True).strip()

        # 3. Synthesize accessible explanation & diagram structure
        cap_lower = visual_caption.lower()
        if any(w in cap_lower for w in ("chart", "bar", "pie", "plot")):
            diagram_type = "Chart / Data Plot"
        elif any(w in cap_lower for w in ("diagram", "flow", "arrow", "box")):
            diagram_type = "Flowchart / Science Diagram"
        elif any(w in cap_lower for w in ("handwriting", "note", "paper", "text")):
            diagram_type = "Handwritten / Printed Notes"
        else:
            diagram_type = "Educational Illustration"

        title = labels[0] if labels else visual_caption.capitalize()
        relationships = [
            f"{labels[i]} connects to {labels[i + 1]}" for i in range(min(len(labels) - 1, 6))
        ]

        if labels:
            description = (
                f"Diagram type: {diagram_type}. Visual overview: {visual_caption}. "
                f"The diagram contains {len(labels)} readable text elements arranged from top to bottom: "
                f"{', '.join(labels[:10])}."
            )
        else:
            description = (
                f"Diagram type: {diagram_type}. Visual overview: {visual_caption}. No embedded text labels were detected in this image."
            )
            reading_order = ["Step 1: " + visual_caption]

        return description, labels, reading_order, ocr_text, diagram_type, title, relationships


engine = MultimodalEngine()
