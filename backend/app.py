from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from backend.realtime import REGION_FEEDS, generate_stream

app = FastAPI(title="Real-Time Drone Detection Morocco")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "Real-time drone detection API is running"}


@app.get("/regions")
def get_regions():
    return {
        name: {
            "lat": data["lat"],
            "lng": data["lng"],
            "source_type": data["source_type"],
            "configured": True
        }
        for name, data in REGION_FEEDS.items()
    }


@app.get("/stream/{region_name}")
def stream_region(
    region_name: str,
    mode: str = Query("detect", enum=["detect", "track"]),
    conf: float = 0.5
):
    return StreamingResponse(
        generate_stream(region_name, mode=mode, conf=conf),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )