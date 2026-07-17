"""
routers/emotions.py — Emotion Metadata Endpoints
"""

from fastapi import APIRouter
from models.schemas import EmotionMeta, EmotionLabel, EmotionsListResponse
from services.emotion_service import EMOTIONS, EMOTION_META

router = APIRouter()


@router.get("/", response_model=EmotionsListResponse)
async def list_emotions():
    """Return all supported emotion classes with metadata."""
    items = [
        EmotionMeta(
            label=EmotionLabel(e),
            color=EMOTION_META[e]["color"],
            emoji=EMOTION_META[e]["emoji"],
            description=EMOTION_META[e]["description"],
        )
        for e in EMOTIONS
    ]
    return EmotionsListResponse(emotions=items, total=len(items))


@router.get("/{emotion}", response_model=EmotionMeta)
async def get_emotion(emotion: EmotionLabel):
    """Return metadata for a single emotion."""
    e = emotion.value
    return EmotionMeta(
        label=emotion,
        color=EMOTION_META[e]["color"],
        emoji=EMOTION_META[e]["emoji"],
        description=EMOTION_META[e]["description"],
    )
