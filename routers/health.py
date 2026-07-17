from fastapi import APIRouter
import cv2
import tensorflow as tf

router = APIRouter()

@router.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model_path": "DeepFace",
        "opencv_version": cv2.__version__,
        "tensorflow_version": tf.__version__,
    }