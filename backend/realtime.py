from pathlib import Path
from ultralytics import YOLO
import cv2
import time
import yt_dlp

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "yolov8n" / "best.pt"

model = YOLO(str(MODEL_PATH))

REGION_FEEDS = {
    "Marrakech": {
        "lat": 31.6295,
        "lng": -7.9811,
        "source_type": "video",
        "source": str(ROOT_DIR / "data" / "feeds" / "marrakech_drone.mp4")
    },
    "Casablanca": {
        "lat": 33.5731,
        "lng": -7.5898,
        "source_type": "video",
        "source": str(ROOT_DIR / "data" / "feeds" / "casablanca_no_drone.mp4")
    },
    "Rabat": {
        "lat": 34.0209,
        "lng": -6.8416,
        "source_type": "video",
        "source": str(ROOT_DIR / "data" / "feeds" / "rabat_drone.mp4")
    },
    "Fes": {
        "lat": 34.0181,
        "lng": -5.0078,
        "source_type": "video",
        "source": str(ROOT_DIR / "data" / "feeds" / "fes_no_drone.mp4")
    }
}


def get_youtube_stream_url(youtube_url: str) -> str:
    ydl_opts = {
        "format": "best[ext=mp4]/best",
        "quiet": True
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
        return info["url"]


def open_source(region_name: str):
    region = REGION_FEEDS[region_name]
    source_type = region["source_type"]
    source = region["source"]

    if source_type == "webcam":
        return cv2.VideoCapture(0)

    if source_type == "rtsp":
        return cv2.VideoCapture(source)

    if source_type == "youtube":
        stream_url = get_youtube_stream_url(source)
        return cv2.VideoCapture(stream_url)

    return cv2.VideoCapture(source)


def generate_stream(region_name: str, mode: str = "detect", conf: float = 0.5):
    if region_name not in REGION_FEEDS:
        raise ValueError("Unknown region")

    cap = open_source(region_name)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source for region: {region_name}")

    while True:
        success, frame = cap.read()

        if not success:
            # loop video feeds to simulate continuous real-time stream
            cap.release()
            time.sleep(0.5)
            cap = open_source(region_name)
            continue

        if mode == "track":
            results = model.track(
                frame,
                conf=conf,
                tracker="bytetrack.yaml",
                persist=True,
                verbose=False
            )
        else:
            results = model.predict(
                frame,
                conf=conf,
                verbose=False
            )

        annotated_frame = results[0].plot()

        ret, buffer = cv2.imencode(".jpg", annotated_frame)

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )