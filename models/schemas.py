"""
models/schemas.py — Pydantic Request / Response Schemas
=========================================================
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from enum import Enum


# ── Enums ────────────────────────────────────────────────────────────────────
class EmotionLabel(str, Enum):
    angry    = "Angry"
    disgust  = "Disgust"
    fear     = "Fear"
    happy    = "Happy"
    neutral  = "Neutral"
    sad      = "Sad"
    surprise = "Surprise"


# ── Face detection result ────────────────────────────────────────────────────
class BoundingBox(BaseModel):
    x: int = Field(..., description="Top-left X coordinate")
    y: int = Field(..., description="Top-left Y coordinate")
    width:  int = Field(..., description="Box width in pixels")
    height: int = Field(..., description="Box height in pixels")


class EmotionProbability(BaseModel):
    emotion:    EmotionLabel
    confidence: float = Field(..., ge=0.0, le=1.0, description="Probability 0–1")


class FaceResult(BaseModel):
    face_id:        int
    bounding_box:   BoundingBox
    dominant_emotion: EmotionLabel
    confidence:     float = Field(..., ge=0.0, le=1.0)
    probabilities:  List[EmotionProbability]


# ── API Responses ─────────────────────────────────────────────────────────────
class DetectionResponse(BaseModel):
    success:       bool
    image_width:   int
    image_height:  int
    faces_detected: int
    faces:         List[FaceResult]
    processing_time_ms: float


class Base64Request(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image (with or without data URI prefix)")
    include_annotated: bool = Field(False, description="Return base64-encoded annotated image")


class Base64DetectionResponse(DetectionResponse):
    annotated_image_base64: Optional[str] = None


class HealthResponse(BaseModel):
    status:        str
    model_loaded:  bool
    model_path:    str
    opencv_version: str
    tensorflow_version: str


class EmotionMeta(BaseModel):
    label:   EmotionLabel
    color:   str      # hex
    emoji:   str
    description: str


class EmotionsListResponse(BaseModel):
    emotions: List[EmotionMeta]
    total: int


# ── WebSocket frame ──────────────────────────────────────────────────────────
class WSFrameRequest(BaseModel):
    """Sent by client over WebSocket — base64 JPEG frame."""
    frame_base64: str
    frame_id: Optional[int] = None


class WSFrameResponse(BaseModel):
    """Sent by server for each processed frame."""
    frame_id:      Optional[int]
    faces_detected: int
    faces:         List[FaceResult]
    processing_time_ms: float
