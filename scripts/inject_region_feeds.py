"""
scripts/inject_region_feeds.py
================================
Generates synthetic video feeds for all 12 Morocco regions by:
  1. Using existing feeds (marrakech, casablanca, rabat) as base material
  2. Overlaying a region-specific HUD (region name, coordinates, timestamp,
     simulated radar arc) to make each feed look unique
  3. Writing output to data/feeds/<region>_<drone|no_drone>.mp4

Run once from repo root:
  python -m scripts.inject_region_feeds

Requirements: opencv-python, numpy  (already in requirements.txt)
"""

import cv2
import numpy as np
from pathlib import Path
import time
import math
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR  = Path(__file__).resolve().parent.parent
FEEDS_DIR = ROOT_DIR / "data" / "feeds"
FEEDS_DIR.mkdir(parents=True, exist_ok=True)

# ── Source videos (must already exist) ───────────────────────────────────────
SOURCES = {
    True:  [
        FEEDS_DIR / "marrakech_drone.mp4",
        FEEDS_DIR / "rabat_drone.mp4",
    ],
    False: [
        FEEDS_DIR / "casablanca_no_drone.mp4",
    ],
}

# ── Region definitions ────────────────────────────────────────────────────────
REGIONS = {
    "fes":         {"lat": 34.0331, "lng": -5.0003,  "has_drone": True,  "source_type": "radar"},
    "tanger":      {"lat": 35.7595, "lng": -5.8340,  "has_drone": False, "source_type": "radar"},
    "agadir":      {"lat": 30.4278, "lng": -9.5981,  "has_drone": True,  "source_type": "uav"},
    "oujda":       {"lat": 34.6867, "lng": -1.9114,  "has_drone": False, "source_type": "radar"},
    "meknes":      {"lat": 33.8935, "lng": -5.5473,  "has_drone": True,  "source_type": "uav"},
    "laayoune":    {"lat": 27.1253, "lng": -13.1625, "has_drone": False, "source_type": "satellite"},
    "ouarzazate":  {"lat": 30.9189, "lng": -6.8934,  "has_drone": True,  "source_type": "satellite"},
    "dakhla":      {"lat": 23.7136, "lng": -15.9355, "has_drone": False, "source_type": "radar"},
    "nador":       {"lat": 35.1740, "lng": -2.9287,  "has_drone": True,  "source_type": "uav"},
}


# ─── HUD overlay helpers ──────────────────────────────────────────────────────

def draw_hud(frame: np.ndarray, region: str, info: dict, frame_idx: int) -> np.ndarray:
    """Draw a military-style HUD on the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Scan line effect
    for y in range(0, h, 4):
        cv2.line(overlay, (0, y), (w, y), (0, 0, 0), 1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

    # Top-left info block
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC")
    cv2.putText(frame, f"REGION: {region.upper()}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"LAT {info['lat']:.4f}  LNG {info['lng']:.4f}", (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, ts, (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 180, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"SRC: {info['source_type'].upper()}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 180, 0), 1, cv2.LINE_AA)

    # Top-right status
    status     = "DRONE DETECTED" if info["has_drone"] else "CLEAR"
    status_col = (0, 0, 220) if info["has_drone"] else (0, 220, 0)
    txt_sz     = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
    cv2.putText(frame, status, (w - txt_sz[0] - 10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_col, 2, cv2.LINE_AA)

    # Bottom border
    cv2.line(frame, (0, h-20), (w, h-20), (0, 150, 0), 1)
    cv2.putText(frame, "MOROCCO AIRSPACE MONITORING  |  AI DRONE DETECTION", (10, h-6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 0), 1, cv2.LINE_AA)

    # Rotating radar sweep (bottom-right corner)
    cr, cx, cy = 50, w-65, h-75
    angle = (frame_idx * 3) % 360
    end_x = int(cx + cr * math.cos(math.radians(angle)))
    end_y = int(cy + cr * math.sin(math.radians(angle)))
    cv2.circle(frame,  (cx, cy), cr,  (0, 100, 0), 1)
    cv2.circle(frame,  (cx, cy), cr//2, (0, 80, 0), 1)
    cv2.line(frame, (cx, cy), (end_x, end_y), (0, 220, 0), 1)

    # Corner brackets
    bl = 18
    for (px, py), (dx, dy) in [
        ((5, 5), (1, 1)), ((w-5, 5), (-1, 1)),
        ((5, h-5), (1, -1)), ((w-5, h-5), (-1, -1))
    ]:
        cv2.line(frame, (px, py), (px + bl*dx, py), (0, 200, 0), 2)
        cv2.line(frame, (px, py), (px, py + bl*dy), (0, 200, 0), 2)

    return frame


# ─── Main ────────────────────────────────────────────────────────────────────

def generate_feed(region: str, info: dict, source_path: Path, out_path: Path):
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        logger.error("Cannot open source: %s", source_path)
        return

    fps  = cap.get(cv2.CAP_PROP_FPS) or 25
    w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    frame_idx = 0
    max_frames = int(fps * 30)   # 30-second clips

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                break

        frame = draw_hud(frame, region, info, frame_idx)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    logger.info("Written: %s  (%d frames)", out_path.name, frame_idx)


if __name__ == "__main__":
    for region, info in REGIONS.items():
        suffix     = "drone" if info["has_drone"] else "no_drone"
        out_path   = FEEDS_DIR / f"{region}_{suffix}.mp4"

        if out_path.exists():
            logger.info("Skipping %s (already exists)", out_path.name)
            continue

        # Pick source
        candidates = SOURCES[info["has_drone"]]
        source     = next((p for p in candidates if p.exists()), None)
        if source is None:
            logger.warning("No source video for has_drone=%s – skipping %s", info["has_drone"], region)
            continue

        logger.info("Generating %s  ←  %s", out_path.name, source.name)
        generate_feed(region, info, source, out_path)

    logger.info("Done – all feeds are in %s", FEEDS_DIR)
