"""Pydantic schemas for Module 1 Multimodal AI."""
from typing import List, Optional
from pydantic import BaseModel, Field


class TextQuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)


class StructuredForAudio(BaseModel):
    introduction: str
    main_points: List[str]
    conclusion: str


class Module1TextResponse(BaseModel):
    answer: str
    structured_for_audio: StructuredForAudio
    model_used: str


class Module1AudioResponse(BaseModel):
    transcript: str
    answer: str
    structured_for_audio: Optional[StructuredForAudio] = None


class Module1VideoResponse(BaseModel):
    summary: str
    key_points: List[str]
    transcript: str = ""
    frames_analyzed: int = 0


class Module1ImageResponse(BaseModel):
    description: str
    labels: List[str]
    reading_order: List[str]
    ocr_text: str = ""
    diagram_type: str = "Educational Diagram"
    title: str = "Untitled Diagram"
    relationships: List[str] = []
    overall_explanation: str = ""
    important_observations: List[str] = []
    easy_summary: str = ""
    ocr_uncertain_notes: str = ""
    provider_used: str = ""
    model_used: str = ""
    image_dimensions: str = ""
    latency_ms: Optional[float] = None


class DiagramFollowupRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1500)
    diagram_context: dict
    history: List[dict] = []


class DiagramFollowupResponse(BaseModel):
    answer: str
    model_used: str
