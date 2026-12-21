# EmoSense 🎭
### Real-Time Facial Emotion Detection System

> Detects 7 facial emotions in real time from a live webcam feed. Built with a FastAPI + WebSocket backend, an OpenCV face-detection pipeline, and a browser-based UI.

---

## 📌 Overview

EmoSense is a real-time facial emotion recognition system. A browser captures webcam frames and streams them to a **FastAPI** backend over a **WebSocket**; the backend runs face detection and emotion classification and streams the results back for live, on-screen overlay.

The project has **two tracks**:

1. **Inference / deployment track** — the live API uses the **DeepFace** library for emotion analysis, chosen for stability and speed in the real-time demo.
2. **Model-training track** — a separate training pipeline (`train_emotion_model.py`) fine-tunes an **EfficientNetB0** transfer-learning model on FER-2013, reaching **~64.7% validation accuracy** (near human-level on this benchmark).

| Property | Detail |
|---|---|
| **Deployed inference** | DeepFace (`detector_backend='opencv'`) |
| **Trained model** | EfficientNetB0 transfer learning (ImageNet → FER-2013) |
| **Dataset** | FER-2013 (35,887 images, 7 emotion classes) |
| **Validation accuracy (trained model)** | ~64.7% |
| **Backend** | FastAPI + WebSocket |
| **Face detector** | OpenCV SSD (ResNet-10, `res10_300x300`) / DeepFace backend |
| **Frontend** | HTML + JavaScript webcam client (`frontend.html`) |

---

## 🎯 Emotion Classes

Angry · Disgust · Fear · Happy · Sad · Surprise · Neutral

---

## 🗂️ Project Structure

```
EMOSENSE-EMOTION-DETECTION-SYSTEM/
├── main.py                       # FastAPI app entry (mounts health + detection routers)
├── train_emotion_model.py        # EfficientNetB0 transfer-learning training script
├── download_model.py             # fetches the OpenCV SSD face-detector weights
├── download_model_alt.py         # alternate download helper
├── services/
│   └── emotion_service.py        # DeepFace-based emotion inference
├── routers/
│   ├── detection.py              # POST /detect/image, WS /detect/ws
│   ├── health.py                 # GET /health
│   └── emotions.py               # emotion metadata endpoints
├── models/
│   └── schemas.py                # Pydantic request/response schemas
├── core/
│   └── config.py                 # app settings
├── utils/
│   └── validators.py             # input validation helpers
├── frontend.html                 # browser webcam UI (WebSocket client)
├── emotion_model.keras           # trained EfficientNetB0 model (from training script)
├── res10_300x300_ssd_iter_140000.caffemodel
├── deploy.prototxt               # OpenCV SSD face-detector config
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone
git clone https://github.com/bipanshu1001/emosense-emotion-detection-system.git
cd emosense-emotion-detection-system

# 2. Virtual environment
python -m venv venv
source venv/bin/activate        # Linux / Mac
venv\Scripts\activate           # Windows

# 3. Dependencies
pip install -r requirements.txt
pip install deepface            # used by the inference service
```

> **Face-detector weights:** run `python download_model.py` (or `download_model_alt.py`) to fetch `res10_300x300_ssd_iter_140000.caffemodel` if it is not already present.

---

## 🚀 Running the App

### Start the backend
```bash
uvicorn main:app --reload --port 8000
```

### Open the frontend
Open `frontend.html` in your browser. It connects to the WebSocket endpoint, streams webcam frames, and overlays the detected emotion in real time.

---

## 🔌 API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET`  | `/health` | Service + version info |
| `POST` | `/detect/image` | Detect emotions in a single uploaded image (multipart file) |
| `WS`   | `/detect/ws` | Stream base64 webcam frames; returns per-frame results as JSON |

**Real-time note:** the WebSocket handler processes every 3rd frame to keep up with the stream without backlogging.

---

## 🧠 Trained Model Architecture (training track)

`train_emotion_model.py` builds a transfer-learning model on top of EfficientNetB0:

```
Input (96 × 96 × 3 RGB)
      │
      ▼
EfficientNetB0 (ImageNet-pretrained, last 20 layers fine-tuned)
      │
      ▼
GlobalAveragePooling2D → BatchNormalization
      │
      ▼
Dense(256, ReLU) → Dropout(0.5)
      │
      ▼
Dense(7, Softmax)
```

**Training configuration:**

| Parameter | Value |
|---|---|
| Base model | EfficientNetB0 (transfer learning) |
| Input size | 96 × 96 RGB |
| Optimizer | Adam (lr = 1e-3) |
| Loss | Categorical Crossentropy |
| Augmentation | rotation, shifts, zoom, horizontal flip, brightness |
| Callbacks | ModelCheckpoint, EarlyStopping, ReduceLROnPlateau |
| Validation accuracy | ~64.7% |

> FER-2013 is a hard benchmark — reported human-level accuracy is ~65%, so this model is competitive with human performance.

---

## 📊 Results

| Metric | Value |
|---|---|
| Validation accuracy (trained model) | **~64.7%** |
| Dataset size | 35,887 images |
| Classes | 7 emotions |
| Real-time | WebSocket streaming, every-3rd-frame processing |

---

## 🧰 Tech Stack

FastAPI · Uvicorn · WebSocket · DeepFace · TensorFlow / Keras · EfficientNetB0 · OpenCV · Pydantic · NumPy

---

## 🧪 Known Issues / TODO

- [ ] `train_emotion_model.py` references `train_gen` but defines `train_datagen` — rename so the generators match before running.
- [ ] Unify the two tracks: optionally serve the trained `emotion_model.keras` through the API instead of DeepFace.
- [ ] `core/config.py` has a hardcoded local `MODEL_PATH` — make it relative / env-configurable.
- [ ] Add multi-face detection and an emotion-history graph in the UI.
- [ ] Export the model to TensorFlow Lite for mobile.

---

## 👤 Author

**Bipanshu Kashyap** — B.Tech Computer Science, Graphic Era University, Dehradun
- GitHub: [@bipanshu1001](https://github.com/bipanshu1001)
- LinkedIn: [bipanshu-kashyap-925785321](https://www.linkedin.com/in/bipanshu-kashyap-925785321/)
- Email: kashyapbipanshu@gmail.com

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

<p align="center">Made with ❤️ by Bipanshu Kashyap</p>
