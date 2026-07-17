import cv2
import numpy as np
import base64
import time

from deepface import DeepFace

from models.schemas import (
    FaceResult, BoundingBox, EmotionProbability,
    EmotionLabel, DetectionResponse
)


class EmotionService:
    def __init__(self):
        print("✅ Using DeepFace (no local model)")

    def analyse_frame(self, frame):
        start = time.time()
        results = []

        try:
            analysis = DeepFace.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=False,
                detector_backend='opencv'   # ✅ stable
            )

            if isinstance(analysis, list):
                analysis = analysis[0]

            region = analysis.get("region", {})
            emotions = analysis.get("emotion", {})

            if emotions:
                dominant = max(emotions, key=emotions.get)
                confidence = emotions[dominant] / 100.0

                results.append(
                    FaceResult(
                        face_id=0,
                        bounding_box=BoundingBox(
                            x=int(region.get("x", 0)),
                            y=int(region.get("y", 0)),
                            width=int(region.get("w", 0)),
                            height=int(region.get("h", 0)),
                        ),
                        dominant_emotion=EmotionLabel(dominant.capitalize()),
                        confidence=round(confidence, 4),
                        probabilities=[
                            EmotionProbability(
                                emotion=EmotionLabel(e.capitalize()),
                                confidence=float(emotions[e] / 100.0)
                            ) for e in emotions
                        ],
                    )
                )

        except Exception as e:
            print("DeepFace error:", e)

        return results, (time.time() - start) * 1000

    def analyse_bytes(self, image_bytes):
        arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        faces, ms = self.analyse_frame(frame)

        return DetectionResponse(
            success=True,
            image_width=frame.shape[1],
            image_height=frame.shape[0],
            faces_detected=len(faces),
            faces=faces,
            processing_time_ms=round(ms, 2),
        )


emotion_service = EmotionService()