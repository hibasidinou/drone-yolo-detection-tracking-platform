"""
app.py  –  FastAPI entrypoint v2.2
New: POST /feeds/refresh  → hot-reload new video files without restart
"""

from pathlib import Path
import cv2
from fastapi import FastAPI, Query, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse

from backend.realtime       import REGION_FEEDS, generate_stream, refresh_feeds
from backend.detector       import get_available_models
from backend.privacy_filter import anonymize_image_bytes
from backend.benchmark      import load_benchmark_results

ROOT_DIR = Path(__file__).resolve().parents[1]

app = FastAPI(title="Morocco Drone Detection Platform", version="2.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "Morocco Drone Detection Platform v2.2", "status": "running"}


@app.get("/regions")
def get_regions():
    return {
        name: {
            "lat":         d["lat"],
            "lng":         d["lng"],
            "source_type": d["source_type"],
            "has_drone":   d["has_drone"],
            "group":       d.get("group", "Morocco"),
            "configured":  True,
        }
        for name, d in REGION_FEEDS.items()
    }


@app.post("/feeds/refresh")
def refresh_video_feeds():
    """Hot-reload: scan data/feeds/ for new .mp4 files without restarting."""
    names = refresh_feeds()
    return {"regions": names, "count": len(names)}


@app.get("/models")
def list_models():
    """
    Returns all known models with availability status.
    Auto-discovers weights from multiple folder layouts.
    Returns a safe static registry if detector.py fails to import.
    """
    # Static registry — always returned even if YOLO/ultralytics not installed
    STATIC = {
        "yolov8n":  {"label":"YOLOv8n",        "family":"YOLOv8",  "size":"nano",  "params_M":3.2,  "year":2023},
        "yolov8s":  {"label":"YOLOv8s",        "family":"YOLOv8",  "size":"small", "params_M":11.2, "year":2023},
        "yolo11n":  {"label":"YOLOv11n",       "family":"YOLOv11", "size":"nano",  "params_M":2.6,  "year":2024},
        "yolo11s":  {"label":"YOLOv11s",       "family":"YOLOv11", "size":"small", "params_M":9.4,  "year":2024},
        "yolo26n":  {"label":"YOLOv9-N (26n)", "family":"YOLOv9",  "size":"nano",  "params_M":4.0,  "year":2024},
        "yolo26s":  {"label":"YOLOv9-S (26s)", "family":"YOLOv9",  "size":"small", "params_M":7.2,  "year":2024},
    }
    try:
        from backend.detector import MODEL_INFO, get_available_models, _find_weights
        available = get_available_models()
        result = {}
        for mid, info in MODEL_INFO.items():
            wp = _find_weights(mid)
            result[mid] = {
                **info,
                "year":        STATIC.get(mid, {}).get("year", 2024),
                "available":   mid in available,
                "weight_path": str(wp) if wp else None,
            }
        return result
    except Exception as e:
        # Fallback: return static registry with all models unavailable
        import logging
        logging.getLogger(__name__).warning("detector import failed: %s", e)
        return {
            mid: {**info, "available": False, "weight_path": None}
            for mid, info in STATIC.items()
        }


@app.get("/benchmark")
def get_benchmark():
    return JSONResponse(content=load_benchmark_results())


@app.get("/plots/{model_id}/{filename}")
def serve_plot(model_id: str, filename: str):
    """Serve validation plot images directly. Called by the frontend <img> tags."""
    from fastapi.responses import FileResponse
    from backend.benchmark import _find_validation_plots_dir
    plots_dir = _find_validation_plots_dir(model_id)
    if not plots_dir:
        raise HTTPException(404, f"No plots found for {model_id}")
    img_path = plots_dir / filename
    if not img_path.exists():
        raise HTTPException(404, f"Plot not found: {filename}")
    # Determine media type
    suffix = img_path.suffix.lower()
    media  = "image/jpeg" if suffix in (".jpg",".jpeg") else "image/png"
    return FileResponse(str(img_path), media_type=media,
                        headers={"Cache-Control": "public, max-age=3600"})


@app.get("/stream/{region_name}")
def stream_region(
    region_name: str,
    mode:     str   = Query("detect", enum=["detect", "track"]),
    conf:     float = Query(0.5, ge=0.1, le=1.0),
    model_id: str   = Query("yolov8n"),
    privacy:  bool  = Query(True),
):
    if region_name not in REGION_FEEDS:
        raise HTTPException(404, f"Region '{region_name}' not found")
    return StreamingResponse(
        generate_stream(region_name, mode=mode, conf=conf,
                        model_id=model_id, privacy=privacy),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/anonymize")
async def anonymize_upload(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only image files accepted")
    raw = await file.read()
    try:
        result = anonymize_image_bytes(raw)
    except Exception as e:
        raise HTTPException(500, f"Anonymization error: {e}")
    return StreamingResponse(
        iter([result]), media_type="image/jpeg",
        headers={"Content-Disposition": f'attachment; filename="anon_{file.filename}"'},
    )


@app.get("/debug/models")
def debug_models():
    """
    Diagnostic endpoint — shows ROOT_DIR and every path searched for each model.
    Open http://127.0.0.1:8000/debug/models when a model shows as unavailable.
    """
    from backend.detector import MODEL_INFO, ROOT_DIR, _candidates, _find_weights
    result = {}
    for mid in MODEL_INFO:
        found    = _find_weights(mid)
        searched = [str(p) for p in _candidates(mid)]
        result[mid] = {
            "found":         bool(found),
            "found_at":      str(found) if found else None,
            "paths_checked": searched,
        }
    missing = [k for k,v in result.items() if not v["found"]]
    return {
        "ROOT_DIR": str(ROOT_DIR),
        "models":   result,
        "missing":  missing,
        "fix":      f"Place best.pt inside ROOT_DIR/models/<model_id>/best.pt",
        "example":  str(ROOT_DIR / "models" / "yolo11n" / "best.pt"),
    }


@app.get("/debug/benchmark")
def debug_benchmark():
    """
    Shows exactly what results.csv and validation_plots were found for each model.
    Open http://127.0.0.1:8000/debug/benchmark to diagnose missing plots/metrics.
    """
    from backend.benchmark import MODEL_META, _find_results_csv, _find_validation_plots_dir, _name_variants, ROOT_DIR as BROOT
    result = {}
    for mid in MODEL_META:
        csv_p    = _find_results_csv(mid)
        plots_d  = _find_validation_plots_dir(mid)
        variants = _name_variants(mid)
        result[mid] = {
            "name_variants_searched": variants,
            "results_csv":  {"found": bool(csv_p),    "path": str(csv_p)    if csv_p    else None},
            "plots_dir":    {"found": bool(plots_d),  "path": str(plots_d)  if plots_d  else None},
        }
    return {
        "ROOT_DIR": str(BROOT),
        "models": result,
        "tip": "For yolov26n folders: both 'yolo26n*' and 'yolov26n*' are matched automatically"
    }


@app.get("/debug/feeds")
def debug_feeds():
    """Shows which video files actually exist on disk for each region."""
    from backend.realtime import FEEDS_DIR
    result = {}
    for name, data in REGION_FEEDS.items():
        path   = FEEDS_DIR / data["video"]
        exists = path.exists()
        result[name] = {
            "video":     data["video"],
            "exists":    exists,
            "has_drone": data["has_drone"],
            "group":     data.get("group", "Morocco"),
            "path":      str(path),
        }
    missing = [n for n, d in result.items() if not d["exists"]]
    return {"regions": result, "missing_videos": missing, "total": len(result)}


@app.post("/anonymize-video")
async def anonymize_video_upload(file: UploadFile = File(...)):
    """
    Upload a video → receive it back with faces and plates blurred on every frame.
    Processes with OpenCV, returns MP4.
    """
    import tempfile, shutil, subprocess
    from backend.privacy_filter import anonymize_frame

    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(400, "Only video files accepted")

    # Save upload to temp file
    suffix = Path(file.filename).suffix if file.filename else ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
        shutil.copyfileobj(file.file, tmp_in)
        tmp_in_path = tmp_in.name

    tmp_out_path = tmp_in_path.replace(suffix, "_anon.mp4")

    try:
        cap = cv2.VideoCapture(tmp_in_path)
        if not cap.isOpened():
            raise HTTPException(400, "Cannot open video file")

        fps    = cap.get(cv2.CAP_PROP_FPS) or 25
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Resize to max 640px wide for processing speed
        if width > 640:
            scale  = 640 / width
            width  = 640
            height = int(height * scale)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        tmp_raw = tmp_out_path.replace(".mp4", "_raw.mp4")
        writer  = cv2.VideoWriter(tmp_raw, fourcc, fps, (width, height))

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame.shape[1] != width:
                frame = cv2.resize(frame, (width, height))
            frame = anonymize_frame(frame)
            writer.write(frame)
            frame_idx += 1

        cap.release()
        writer.release()

        # Re-encode with ffmpeg for browser compatibility (H.264)
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-i", tmp_raw,
            "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-preset", "ultrafast",
            tmp_out_path
        ]
        try:
            subprocess.run(ffmpeg_cmd, check=True,
                           capture_output=True, timeout=300)
            output_path = tmp_out_path
        except Exception:
            # ffmpeg failed, serve raw mp4
            output_path = tmp_raw

        def iterfile():
            with open(output_path, "rb") as f:
                while chunk := f.read(1024 * 64):
                    yield chunk
            # Cleanup
            import os
            for p in [tmp_in_path, tmp_raw, tmp_out_path]:
                try: os.unlink(p)
                except: pass

        return StreamingResponse(
            iterfile(),
            media_type="video/mp4",
            headers={"Content-Disposition": f'attachment; filename="anon_{file.filename}"'},
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Video processing error: {e}")

@app.post("/benchmark/measure-speed")
async def measure_speed():
    """
    Measures inference latency per model.
    Runs in a background thread so the HTTP connection never times out.
    Uses 5 timed passes — fast (~10-30s total on CPU), accurate enough for FPS display.
    """
    import asyncio, time, json, numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from backend.detector import get_available_models, load_model

    SPEED_FILE = ROOT_DIR / "outputs" / "benchmark" / "speed_results.json"
    SPEED_FILE.parent.mkdir(parents=True, exist_ok=True)

    available = get_available_models()
    if not available:
        raise HTTPException(400, "No models available to benchmark")

    def _run_benchmark():
        results = {}
        dummy   = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        for model_id in available:
            try:
                model = load_model(model_id)
                # 2 warm-up passes (not counted)
                for _ in range(2):
                    model.predict(dummy, verbose=False)
                # 5 timed passes — fast on CPU, good enough for FPS estimate
                times = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    model.predict(dummy, verbose=False)
                    times.append((time.perf_counter() - t0) * 1000)
                ms  = round(float(sorted(times)[len(times)//2]), 2)  # median
                fps = round(1000 / ms, 1)
                results[model_id] = {"inference_ms": ms, "fps": fps}
            except Exception as e:
                results[model_id] = {"error": str(e)[:120]}
        SPEED_FILE.write_text(json.dumps(results, indent=2))
        return results

    # Run in thread pool so async event loop isn't blocked
    loop    = asyncio.get_event_loop()
    results = await loop.run_in_executor(ThreadPoolExecutor(max_workers=1), _run_benchmark)
    return {"results": results, "saved_to": str(SPEED_FILE)}


@app.get("/benchmark/speed")
def get_speed_results():
    """Return previously measured speed results (run /benchmark/measure-speed first)."""
    import json
    SPEED_FILE = ROOT_DIR / "outputs" / "benchmark" / "speed_results.json"
    if not SPEED_FILE.exists():
        return {}
    try:
        return json.loads(SPEED_FILE.read_text())
    except Exception:
        return {}

