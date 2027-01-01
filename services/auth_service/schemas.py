"""Pydantic schemas for Auth Service."""
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

from services.shared.schemas import UserRole


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=100)
    role: UserRole = UserRole.STUDENT


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: Optional[str] = None


class AccessibilityPreferences(BaseModel):
    font_size: str = Field(default="large", pattern="^(normal|large|xlarge)$")
    high_contrast: bool = False
    theme: str = Field(default="light", pattern="^(light|dark)$")
    reduced_motion: bool = False
    tts_enabled: bool = True
    speech_rate: float = Field(default=1.0, ge=0.5, le=2.0)
    preferred_voice: str = ""
    keyboard_hints: bool = True
    auto_speak_answers: bool = True


class UserPublic(BaseModel):
    id: str
    email: str
    full_name: str
    role: UserRole
    is_active: bool = True
    accessibility: AccessibilityPreferences = Field(default_factory=AccessibilityPreferences)
    created_at: datetime


class AuthResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: UserPublic


class LearningHistoryItem(BaseModel):
    id: Optional[str] = None
    user_id: str
    module: str
    action: str
    input_summary: str
    output_summary: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=100)
    accessibility: Optional[AccessibilityPreferences] = None


class RoleUpdateRequest(BaseModel):
    role: UserRole
    is_active: Optional[bool] = None
