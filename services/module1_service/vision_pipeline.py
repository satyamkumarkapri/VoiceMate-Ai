"""Secure Image Preprocessing, OCR Extraction & Multimodal Vision Analysis for Module 1."""
import io
import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.app.providers import provider_registry
from services.shared.config import get_settings

logger = logging.getLogger("module1_service.vision")

ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
ALLOWED_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/bmp",
    "image/x-ms-bmp",
    "application/octet-stream",
    "",
}
MAX_IMAGE_EDGE = 1600

DIAGRAM_VISION_SYSTEM_PROMPT = (
    "You are VoiceMate AI's Multimodal Accessibility Vision Specialist for visually impaired learners. "
    "Analyze the uploaded educational image, diagram, chart, handwritten notes, or textbook page accurately. "
    "Strictly report only what is visibly present in the image. Never fabricate labels, numbers, axes, or unreadable words. "
    "If handwriting or text is partially blurry or ambiguous, explicitly list it under ocr_uncertain_notes."
)

DIAGRAM_VISION_USER_PROMPT = """Inspect this image and return a single valid JSON object with these exact keys:
{
  "diagram_type": "one of: Flowchart, Block Diagram, UML Diagram, ER Diagram, Circuit Diagram, Architecture Diagram, Network Diagram, Graph, Bar Chart, Line Chart, Pie Chart, Mathematical Diagram, Scientific Illustration, Handwritten Notes, Printed Textbook Page, Table, Engineering Drawing, Educational Screenshot, General Educational Image",
  "title": "concise descriptive title of the image",
  "overall_explanation": "clear, natural spoken-friendly explanation of what the image represents",
  "important_components": ["list of visible labels, nodes, shapes, symbols, axes, or sections"],
  "relationships": ["arrows, connections, flow directions, dependencies, or trends between components"],
  "step_by_step": ["ordered logical reading sequence or process steps from start to finish"],
  "important_observations": ["key facts, visible numeric values with units, formulas, or notable patterns"],
  "easy_summary": "short 2-3 sentence beginner-friendly summary for audio listening",
  "ocr_text": "clean transcription of clearly readable printed or handwritten text preserving headings, steps, equations, and lists",
  "ocr_uncertain_notes": "any blurry/partially illegible text marked as uncertain, or empty string if everything is clear"
}"""


def preprocess_image_bytes(
    raw_bytes: bytes,
    filename: str = "upload.png",
    content_type: str = "",
) -> Tuple[bytes, str, int, int, Image.Image]:
    """Validate, EXIF-orient, flatten alpha, and safely resize an uploaded image."""
    settings = get_settings()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail={"code": "EMPTY_FILE", "message": "Uploaded image is empty."})
    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "FILE_TOO_LARGE",
                "message": f"Image exceeds maximum upload limit of {settings.MAX_UPLOAD_SIZE_MB} MB.",
            },
        )
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct and ct not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail={"code": "UNSUPPORTED_MIME", "message": f"Unsupported image MIME type '{ct}'. Use PNG, JPG, or WEBP."},
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(raw_bytes))
        fmt = (img.format or "").upper()
        if fmt not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail={"code": "UNSUPPORTED_FORMAT", "message": f"Unsupported image format '{fmt}'. Use PNG, JPG, or WEBP."},
            )
        img = ImageOps.exif_transpose(img)
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "CORRUPT_IMAGE", "message": f"Uploaded file '{filename}' is not a valid readable image."},
        ) from exc

    # Flatten transparency onto crisp white background so diagrams/handwriting remain legible
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        img_rgb = bg
    else:
        img_rgb = img.convert("RGB")

    width, height = img_rgb.size
    if width < 8 or height < 8:
        raise HTTPException(
            status_code=400,
            detail={"code": "IMAGE_TOO_SMALL", "message": "Image dimensions are too small to analyze."},
        )

    if max(width, height) > MAX_IMAGE_EDGE:
        img_rgb.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
        width, height = img_rgb.size

    out_buf = io.BytesIO()
    if fmt == "PNG":
        img_rgb.save(out_buf, format="PNG", optimize=True)
        out_mime = "image/png"
    else:
        img_rgb.save(out_buf, format="JPEG", quality=90, optimize=True)
        out_mime = "image/jpeg"

    normalized_bytes = out_buf.getvalue()
    # If PNG is still > 3.5 MB, re-encode as high-quality JPEG for fast API upload
    if len(normalized_bytes) > 3_500_000:
        out_buf = io.BytesIO()
        img_rgb.save(out_buf, format="JPEG", quality=88, optimize=True)
        normalized_bytes = out_buf.getvalue()
        out_mime = "image/jpeg"

    return normalized_bytes, out_mime, width, height, img_rgb


def extract_ocr_with_rapidocr(img_rgb: Image.Image) -> Dict[str, Any]:
    """Optional local RapidOCR pass; returns empty result gracefully if unavailable."""
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return {"labels": [], "reading_order": [], "verified_ocr": "", "uncertain_ocr": ""}

    try:
        ocr = RapidOCR()
        ocr_res, _ = ocr(np.array(img_rgb))
        items: List[Tuple[float, float, str, float]] = []
        if ocr_res:
            for box, text, conf in ocr_res:
                if text and str(text).strip():
                    ys = [pt[1] for pt in box]
                    xs = [pt[0] for pt in box]
                    c_val = float(conf) if conf is not None else 0.8
                    items.append((min(ys), min(xs), str(text).strip(), c_val))

        items.sort(key=lambda t: (round(t[0] / 25), t[1]))
        verified = [t[2] for t in items if t[3] >= 0.55]
        uncertain = [t[2] for t in items if t[3] < 0.55]
        all_labels = [t[2] for t in items]
        return {
            "labels": all_labels,
            "reading_order": [f"Step {i + 1}: {lbl}" for i, lbl in enumerate(all_labels)],
            "verified_ocr": " | ".join(verified),
            "uncertain_ocr": " | ".join(uncertain),
        }
    except Exception as exc:
        logger.warning("RapidOCR pass skipped: %s", type(exc).__name__)
        return {"labels": [], "reading_order": [], "verified_ocr": "", "uncertain_ocr": ""}


def _parse_json_response(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I | re.S).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _as_str_list(val: Any, max_items: int = 25) -> List[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()][:max_items]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


async def analyze_diagram_multimodal(
    raw_bytes: bytes,
    filename: str = "upload.png",
    content_type: str = "",
    local_fallback_fn: Optional[Callable[[Image.Image], Tuple[str, List[str], List[str], str, str, str, List[str]]]] = None,
) -> Dict[str, Any]:
    """Validate/preprocess image and route to vision-capable multimodal provider (with local fallback if unconfigured)."""
    norm_bytes, mime_type, width, height, img_rgb = preprocess_image_bytes(raw_bytes, filename, content_type)
    ocr_data = extract_ocr_with_rapidocr(img_rgb)

    s = get_settings()
    prompt = DIAGRAM_VISION_USER_PROMPT
    if ocr_data["verified_ocr"]:
        prompt += f"\n\nSupplemental local OCR hints (verify visually against image): {ocr_data['verified_ocr'][:800]}"

    gemini = provider_registry.gemini
    if gemini.is_configured:
        vision_models = []
        for candidate in (s.GEMINI_MULTIMODAL_MODEL, s.GEMINI_FAST_MODEL):
            c = (candidate or "").strip()
            if c and c not in vision_models:
                vision_models.append(c)

        errors: List[str] = []
        for mid in vision_models:
            resp = await gemini.generate_vision(
                prompt=prompt,
                image_bytes=norm_bytes,
                mime_type=mime_type,
                model_id=mid,
                max_tokens=1600,
                temperature=0.2,
                json_mode=True,
                system_instruction=DIAGRAM_VISION_SYSTEM_PROMPT,
            )
            if resp.error or not resp.content:
                errors.append(f"{mid}: {resp.error or 'empty response'}")
                continue

            parsed = _parse_json_response(resp.content)
            if parsed:
                diagram_type = str(parsed.get("diagram_type") or "Educational Diagram").strip()
                title = str(parsed.get("title") or "Diagram Analysis").strip()
                overall = str(parsed.get("overall_explanation") or "").strip()
                components = _as_str_list(parsed.get("important_components")) or ocr_data["labels"]
                relationships = _as_str_list(parsed.get("relationships"))
                steps = _as_str_list(parsed.get("step_by_step")) or ocr_data["reading_order"]
                observations = _as_str_list(parsed.get("important_observations"))
                easy_summary = str(parsed.get("easy_summary") or "").strip()
                ocr_text = str(parsed.get("ocr_text") or ocr_data["verified_ocr"] or "").strip()
                uncertain = str(parsed.get("ocr_uncertain_notes") or ocr_data["uncertain_ocr"] or "").strip()
                description = overall or easy_summary or resp.content
            else:
                diagram_type = "Educational Diagram"
                title = os.path.splitext(filename)[0] or "Diagram Analysis"
                description = resp.content.strip()
                components = ocr_data["labels"]
                relationships = []
                steps = ocr_data["reading_order"] or [f"Overview: {description}"]
                observations = []
                easy_summary = description
                ocr_text = ocr_data["verified_ocr"]
                uncertain = ocr_data["uncertain_ocr"]

            return {
                "description": description,
                "labels": components,
                "reading_order": steps,
                "ocr_text": ocr_text,
                "diagram_type": diagram_type,
                "title": title,
                "relationships": relationships,
                "overall_explanation": description,
                "important_observations": observations,
                "easy_summary": easy_summary,
                "ocr_uncertain_notes": uncertain,
                "provider_used": "gemini",
                "model_used": resp.model_id,
                "image_dimensions": f"{width}x{height}",
                "latency_ms": resp.latency_ms,
            }

        raise HTTPException(
            status_code=503,
            detail={
                "code": "VISION_PROVIDER_FAILED",
                "message": "Vision AI provider could not analyze this image right now. Please retry shortly.",
                "provider_errors": errors,
            },
        )

    # Local BLIP+OCR fallback only when no external vision API key is configured and local runtime exists
    if local_fallback_fn is not None:
        try:
            desc, labels, reading_order, ocr_text, d_type, title, rels = local_fallback_fn(img_rgb)
            return {
                "description": desc,
                "labels": labels,
                "reading_order": reading_order,
                "ocr_text": ocr_text,
                "diagram_type": d_type,
                "title": title,
                "relationships": rels,
                "overall_explanation": desc,
                "important_observations": [],
                "easy_summary": desc,
                "ocr_uncertain_notes": ocr_data["uncertain_ocr"],
                "provider_used": "local_blip",
                "model_used": s.MODULE1_VISION_MODEL,
                "image_dimensions": f"{width}x{height}",
                "latency_ms": None,
            }
        except Exception as exc:
            logger.warning("Local BLIP vision fallback unavailable: %s", type(exc).__name__)

    raise HTTPException(
        status_code=503,
        detail={
            "code": "VISION_UNCONFIGURED",
            "message": "Vision analysis requires GEMINI_API_KEY in backend environment variables (or local PyTorch/BLIP weights).",
        },
    )
