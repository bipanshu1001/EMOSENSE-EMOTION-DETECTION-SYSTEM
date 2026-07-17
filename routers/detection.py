from fastapi import APIRouter, UploadFile, File, WebSocket, WebSocketDisconnect
from services.emotion_service import emotion_service
import base64
import json

router = APIRouter()


@router.post("/image")
async def detect(file: UploadFile = File(...)):
    img = await file.read()
    return emotion_service.analyse_bytes(img)


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("✅ WebSocket connected")

    frame_count = 0

    try:
        while True:
            data = await ws.receive_text()
            data = json.loads(data)

            if "frame_base64" not in data:
                continue

            frame_count += 1

            # 🔥 SKIP FRAMES (VERY IMPORTANT)
            if frame_count % 3 != 0:
                continue

            try:
                img_bytes = base64.b64decode(data["frame_base64"])
                result = emotion_service.analyse_bytes(img_bytes)

                await ws.send_json(result.dict())

            except Exception as e:
                print("Frame error:", e)

    except WebSocketDisconnect:
        print("❌ WebSocket disconnected")