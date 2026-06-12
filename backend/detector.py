"""
detector.py  –  Multi-model detector with auto-discovery
=========================================================
Model weights are found by scanning multiple possible folder layouts:

  Layout A (preferred):       models/yolov8n/best.pt
  Layout B (Ultralytics run): runs/yolov8n/weights/best.pt
  Layout C (flat):            models/yolov8n.pt
  Layout D (benchmark):       outputs/yolov8n_10epochs/weights/best.pt

All layouts are scanned automatically. First match wins.
The /models API endpoint shows available=true/false for each model.
"""

from pathlib import Path
from ultralytics import YOLO
import logging

logger   = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parent.parent

# ── Model metadata ────────────────────────────────────────────────────────────
MODEL_INFO = {
    "yolov8n":  {"label": "YOLOv8n",        "family": "YOLOv8",  "size": "nano",  "params_M": 3.2},
    "yolov8s":  {"label": "YOLOv8s",        "family": "YOLOv8",  "size": "small", "params_M": 11.2},
    "yolo11n":  {"label": "YOLOv11n",       "family": "YOLOv11", "size": "nano",  "params_M": 2.6},
    "yolo11s":  {"label": "YOLOv11s",       "family": "YOLOv11", "size": "small", "params_M": 9.4},
    "yolo26n":  {"label": "YOLOv9-N (26n)", "family": "YOLOv9",  "size": "nano",  "params_M": 4.0},
    "yolo26s":  {"label": "YOLOv9-S (26s)", "family": "YOLOv9",  "size": "small", "params_M": 7.2},
}

# Lazy cache
_loaded_models: dict[str, YOLO] = {}


def _find_weights(model_id: str) -> Path | None:
    """
    Search for best.pt in all known folder layouts.
    Returns the first path that exists, or None.
    """
    candidates = [
        # Layout A — preferred
        ROOT_DIR / "models" / model_id / "best.pt",
        # Layout B — Ultralytics train output
        ROOT_DIR / "runs"   / model_id / "weights" / "best.pt",
        ROOT_DIR / "runs"   / f"{model_id}_retrain" / "weights" / "best.pt",
        # Layout C — flat models folder
        ROOT_DIR / "models" / f"{model_id}.pt",
    ]

    # Layout D — outputs/<model_id>*/ (e.g. outputs/yolov8s_10epochs/weights/best.pt)
    outputs_dir = ROOT_DIR / "outputs"
    if outputs_dir.exists():
        for folder in sorted(outputs_dir.iterdir()):
            if folder.is_dir() and folder.name.lower().startswith(model_id.lower()):
                p = folder / "weights" / "best.pt"
                if p not in candidates:
                    candidates.append(p)

    for p in candidates:
        if p.exists():
            logger.debug("Found weights for %s at %s", model_id, p)
            return p

    return None


def get_available_models() -> list[str]:
    """Return model IDs whose weights exist anywhere on disk."""
    return [mid for mid in MODEL_INFO if _find_weights(mid) is not None]


def get_model_path(model_id: str) -> Path:
    """Return the weights path or raise FileNotFoundError."""
    p = _find_weights(model_id)
    if p is None:
        searched = [
            str(ROOT_DIR / "models" / model_id / "best.pt"),
            str(ROOT_DIR / "runs"   / model_id / "weights" / "best.pt"),
            str(ROOT_DIR / "models" / f"{model_id}.pt"),
            f"{ROOT_DIR}/outputs/{model_id}_*/weights/best.pt",
        ]
        raise FileNotFoundError(
            f"Weights for '{model_id}' not found. Searched:\n  "
            + "\n  ".join(searched)
        )
    return p


def load_model(model_id: str) -> YOLO:
    """Return a cached YOLO instance; searches all layouts automatically."""
    if model_id not in MODEL_INFO:
        raise ValueError(f"Unknown model '{model_id}'. Available: {list(MODEL_INFO)}")
    if model_id not in _loaded_models:
        weights = get_model_path(model_id)
        logger.info("Loading %s from %s", model_id, weights)
        _loaded_models[model_id] = YOLO(str(weights))
    return _loaded_models[model_id]
