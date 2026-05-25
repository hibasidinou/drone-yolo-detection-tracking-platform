from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import shutil
import os
import json

from detector import DroneDetector

MODEL_PATH = os.getenv("MODEL_PATH", "models/best_yolov8n.pt")
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="DroneGuard Morocco API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = None


@app.on_event("startup")
def load_model():
    global detector
    detector = DroneDetector(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_path": MODEL_PATH}


@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...), conf: float = Form(0.5)):
    video_path = UPLOAD_DIR / file.filename
    with video_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = detector.predict_video(str(video_path), conf=conf)
    return JSONResponse(result)


@app.post("/track-video")
async def track_video(file: UploadFile = File(...), conf: float = Form(0.5)):
    video_path = UPLOAD_DIR / file.filename
    with video_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = detector.track_video(str(video_path), conf=conf)
    return JSONResponse(result)


@app.get("/latest-map")
def latest_map():
    path = Path("outputs/latest_tracks_morocco.json")
    if not path.exists():
        return {"points": []}

    return {"points": json.loads(path.read_text(encoding="utf-8"))}
