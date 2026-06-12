"""
benchmark.py  –  Load benchmark data from results.csv + validation_plots/
==========================================================================
Expected folder layout — TWO supported patterns, both scanned:

  Pattern A (preferred, per-model benchmark folder):
    outputs/benchmark/
      yolov8n/
        results.csv
        validation_plots/   ← optional, validation images
      yolov8s/
        results.csv
        validation_plots/

  Pattern B (Ultralytics default output folder):
    outputs/
      yolov8n_<N>epochs/
        results.csv             ← NOT here, but...
        validation_plots/
          BoxF1_curve.png
          BoxP_curve.png
          BoxPR_curve.png
          BoxR_curve.png
          confusion_matrix.png
          confusion_matrix_normalized.png
          labels.jpg
          results.png
      yolov8s_10epochs/         ← this is what you have
        validation_plots/
          ...

The loader:
  1. Tries Pattern A first (benchmark/<model_id>/results.csv)
  2. Falls back to discovering outputs/<model_id>*/validation_plots/
  3. Serves plot image paths so the frontend can display them
  4. Returns base64-encoded images in the /benchmark response so the
     frontend can show them without a separate image endpoint
"""

import csv
import logging
from pathlib import Path

logger   = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "outputs" / "benchmark"

# ── Static model metadata ─────────────────────────────────────────────────────
MODEL_META = {
    "yolov8n":  {"label":"YOLOv8n",        "family":"YOLOv8", "size":"nano",  "params_M":3.2,  "flops_G":8.7,  "year":2023},
    "yolov8s":  {"label":"YOLOv8s",        "family":"YOLOv8", "size":"small", "params_M":11.2, "flops_G":28.6, "year":2023},
    "yolo11n":  {"label":"YOLOv11n",       "family":"YOLOv11","size":"nano",  "params_M":2.6,  "flops_G":6.5,  "year":2024},
    "yolo11s":  {"label":"YOLOv11s",       "family":"YOLOv11","size":"small", "params_M":9.4,  "flops_G":21.5, "year":2024},
    "yolo26n":  {"label":"YOLOv9-N (26n)", "family":"YOLOv9", "size":"nano",  "params_M":4.0,  "flops_G":7.7,  "year":2024},
    "yolo26s":  {"label":"YOLOv9-S (26s)", "family":"YOLOv9", "size":"small", "params_M":7.2,  "flops_G":26.7, "year":2024},
}

PLACEHOLDER_MODELS = [
    {"id":"yolov8n", "label":"YOLOv8n",        "family":"YOLOv8",  "params_M":3.2,  "map50":0.712,"map50_95":0.487,"precision":0.748,"recall":0.683,"f1":0.714,"inference_ms":4.2, "model_size_MB":6.2,  "is_placeholder":True},
    {"id":"yolov8s", "label":"YOLOv8s",        "family":"YOLOv8",  "params_M":11.2, "map50":0.756,"map50_95":0.531,"precision":0.791,"recall":0.714,"f1":0.751,"inference_ms":8.1, "model_size_MB":21.5, "is_placeholder":True},
    {"id":"yolo11n", "label":"YOLOv11n",       "family":"YOLOv11", "params_M":2.6,  "map50":0.731,"map50_95":0.508,"precision":0.762,"recall":0.701,"f1":0.730,"inference_ms":3.8, "model_size_MB":5.4,  "is_placeholder":True},
    {"id":"yolo11s", "label":"YOLOv11s",       "family":"YOLOv11", "params_M":9.4,  "map50":0.774,"map50_95":0.549,"precision":0.808,"recall":0.733,"f1":0.769,"inference_ms":7.0, "model_size_MB":18.4, "is_placeholder":True},
    {"id":"yolo26n", "label":"YOLOv9-N (26n)", "family":"YOLOv9",  "params_M":4.0,  "map50":0.744,"map50_95":0.518,"precision":0.778,"recall":0.713,"f1":0.744,"inference_ms":5.1, "model_size_MB":7.9,  "is_placeholder":True},
    {"id":"yolo26s", "label":"YOLOv9-S (26s)", "family":"YOLOv9",  "params_M":7.2,  "map50":0.782,"map50_95":0.558,"precision":0.819,"recall":0.745,"f1":0.780,"inference_ms":9.3, "model_size_MB":14.1, "is_placeholder":True},
]

# ── Known validation plot filenames (in display order) ───────────────────────
PLOT_FILES = [
    ("BoxF1_curve.png",              "F1 Curve",             "chart"),
    ("BoxP_curve.png",               "Precision Curve",      "chart"),
    ("BoxR_curve.png",               "Recall Curve",         "chart"),
    ("BoxPR_curve.png",              "PR Curve",             "chart"),
    ("confusion_matrix_normalized.png","Confusion Matrix (norm.)", "matrix"),
    ("confusion_matrix.png",         "Confusion Matrix",     "matrix"),
    ("results.png",                  "Training Results",     "results"),
    ("labels.jpg",                   "Label Distribution",   "labels"),
]


# ── Folder discovery ──────────────────────────────────────────────────────────
def _name_variants(model_id: str) -> list[str]:
    """
    Return all folder-name prefixes to try for a given model_id.
    Handles the common mistake of using 'yolov11n' instead of 'yolo11n':
      yolov8n  → ["yolov8n"]          (already has 'v', no duplicate)
      yolo11n  → ["yolo11n", "yolov11n"]
      yolo26n  → ["yolo26n", "yolov26n"]
    """
    mid = model_id.lower()
    variants = [mid]
    # If the id starts with "yolo" but NOT "yolov", also try with the "v"
    if mid.startswith("yolo") and not mid.startswith("yolov"):
        variants.append("yolov" + mid[4:])
    # If it starts with "yolov", also try without the "v"
    elif mid.startswith("yolov"):
        variants.append("yolo" + mid[5:])
    return variants


def _find_validation_plots_dir(model_id: str) -> Path | None:
    """
    Find the validation_plots directory for a model.
    Matches both yolo11n* AND yolov11n* folder names.
    """
    outputs_dir = ROOT_DIR / "outputs"

    # Pattern A: outputs/benchmark/<model_id>/validation_plots/
    for bench_name in [model_id, "yolov" + model_id[4:] if model_id.startswith("yolo") else model_id]:
        a = BENCH_DIR / bench_name / "validation_plots"
        if a.exists():
            return a

    # Build all prefix variants to match:
    # yolo11n → try "yolo11n" and "yolov11n"
    # yolo26n → try "yolo26n" and "yolov26n"
    prefixes = _name_variants(model_id)

    # Pattern B: outputs/<model_id>*/validation_plots/
    if outputs_dir.exists():
        for candidate in sorted(outputs_dir.iterdir()):
            if not candidate.is_dir():
                continue
            cname = candidate.name.lower()
            if any(cname.startswith(p) for p in prefixes):
                vp = candidate / "validation_plots"
                if vp.exists():
                    return vp

    return None


def _find_results_csv(model_id: str) -> Path | None:
    """
    Find results.csv for a model.
    Matches both yolo11n* AND yolov11n* folder names.
    """
    # Pattern A: outputs/benchmark/<model_id>/results.csv
    for bench_name in _name_variants(model_id):
        a = BENCH_DIR / bench_name / "results.csv"
        if a.exists():
            return a

    # Pattern B: outputs/<model_id>*/results.csv
    outputs_dir = ROOT_DIR / "outputs"
    prefixes = _name_variants(model_id)
    if outputs_dir.exists():
        for candidate in sorted(outputs_dir.iterdir()):
            if not candidate.is_dir():
                continue
            cname = candidate.name.lower()
            if any(cname.startswith(p) for p in prefixes):
                csv_p = candidate / "results.csv"
                if csv_p.exists():
                    return csv_p

    return None


# ── Image encoder ─────────────────────────────────────────────────────────────
def _load_plots(model_id: str) -> list[dict]:
    """Return list of {key, label, type, url} for available plots. No base64 — URLs only."""
    plots_dir = _find_validation_plots_dir(model_id)
    if not plots_dir:
        return []

    result = []
    for filename, label, plot_type in PLOT_FILES:
        path = plots_dir / filename
        if path.exists():
            result.append({
                "key":      filename.split(".")[0],
                "label":    label,
                "type":     plot_type,
                "url":      f"/plots/{model_id}/{filename}",
                "abs_path": str(path),   # used by the image endpoint
            })
    logger.info("Found %d plots for %s", len(result), model_id)
    return result


# ── CSV parser ────────────────────────────────────────────────────────────────
def _parse_csv(csv_path: Path, model_id: str) -> dict | None:
    try:
        rows = []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append({k.strip(): v.strip() for k, v in row.items()})

        if not rows:
            return None

        def col(name):
            for v in [name, name.strip()]:
                if v in rows[0]: return v
            for k in rows[0]:
                if name.replace(" ","") in k.replace(" ",""): return k
            return None

        map50_col  = col("metrics/mAP50(B)")
        map95_col  = col("metrics/mAP50-95(B)")
        prec_col   = col("metrics/precision(B)")
        rec_col    = col("metrics/recall(B)")
        vbox_col   = col("val/box_loss")
        vcls_col   = col("val/cls_loss")
        tbox_col   = col("train/box_loss")
        epoch_col  = col("epoch")

        def flt(row, c):
            try:   return float(row[c]) if c and c in row else None
            except: return None

        curves = {k: [] for k in ["epoch","map50","map50_95","precision",
                                   "recall","val_box_loss","val_cls_loss","train_box_loss"]}
        for row in rows:
            curves["epoch"].append(int(float(row.get(epoch_col,0) or 0)))
            curves["map50"].append(flt(row, map50_col))
            curves["map50_95"].append(flt(row, map95_col))
            curves["precision"].append(flt(row, prec_col))
            curves["recall"].append(flt(row, rec_col))
            curves["val_box_loss"].append(flt(row, vbox_col))
            curves["val_cls_loss"].append(flt(row, vcls_col))
            curves["train_box_loss"].append(flt(row, tbox_col))

        best_row     = max(rows, key=lambda r: flt(r, map50_col) or 0)
        map50        = flt(best_row, map50_col)
        map95        = flt(best_row, map95_col)
        prec         = flt(best_row, prec_col)
        rec          = flt(best_row, rec_col)
        f1           = (2*prec*rec/(prec+rec)) if prec and rec else None
        total_epochs = len(rows)

        meta        = MODEL_META.get(model_id, {})
        weight_path = ROOT_DIR / "models" / model_id / "best.pt"
        size_mb     = round(weight_path.stat().st_size/1e6, 2) if weight_path.exists() else None

        return {
            "id":            model_id,
            "label":         meta.get("label", model_id),
            "family":        meta.get("family",""),
            "year":          meta.get("year"),
            "params_M":      meta.get("params_M"),
            "flops_G":       meta.get("flops_G"),
            "model_size_MB": size_mb,
            "is_placeholder":False,
            "total_epochs":  total_epochs,
            "best_epoch":    int(float(best_row.get(epoch_col,0) or 0)),
            "map50":         round(map50,4)  if map50  else None,
            "map50_95":      round(map95,4)  if map95  else None,
            "precision":     round(prec,4)   if prec   else None,
            "recall":        round(rec,4)    if rec     else None,
            "f1":            round(f1,4)     if f1     else None,
            "inference_ms":  None,
            "curves":        curves,
        }
    except Exception as e:
        logger.error("Failed to parse %s: %s", csv_path, e)
        return None


# ── Main loader ───────────────────────────────────────────────────────────────
def load_benchmark_results() -> dict:
    """
    Scan for results.csv AND validation_plots/ for every known model.
    Both Pattern A and Pattern B folder layouts are detected automatically.
    """
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    real_models         = {}
    placeholder_lookup  = {m["id"]: m for m in PLACEHOLDER_MODELS}

    for model_id in MODEL_META:

        # Try to load metrics from CSV
        csv_path = _find_results_csv(model_id)
        parsed   = _parse_csv(csv_path, model_id) if csv_path else None

        # Always try to load validation plots (independent of CSV)
        plots = _load_plots(model_id)

        if parsed:
            parsed["plots"] = plots
            real_models[model_id] = parsed
            logger.info(
                "Loaded %s: %d epochs, %d plots",
                model_id, parsed["total_epochs"], len(plots)
            )
        elif plots:
            # Has plots but no CSV yet — create a partial entry
            meta = MODEL_META[model_id]
            real_models[model_id] = {
                "id":            model_id,
                "label":         meta["label"],
                "family":        meta["family"],
                "year":          meta.get("year"),
                "params_M":      meta.get("params_M"),
                "flops_G":       meta.get("flops_G"),
                "model_size_MB": None,
                "is_placeholder":False,
                "plots_only":    True,   # signal to frontend: show plots, no metrics yet
                "total_epochs":  None,
                "map50": None, "map50_95": None,
                "precision": None, "recall": None, "f1": None,
                "inference_ms": None,
                "curves": {},
                "plots": plots,
            }
            logger.info("Loaded %s: plots only (%d), no CSV yet", model_id, len(plots))

    # Build final list
    models = []
    for model_id in MODEL_META:
        if model_id in real_models:
            models.append(real_models[model_id])
        else:
            ph = dict(placeholder_lookup[model_id])
            ph["plots"] = []
            models.append(ph)

    real_count  = len(real_models)
    plots_count = sum(len(m.get("plots", [])) for m in models)

    # Merge speed results if available (generated by /benchmark/measure-speed)
    speed_file = BENCH_DIR / "speed_results.json"
    speed_data = {}
    if speed_file.exists():
        try:
            import json
            speed_data = json.loads(speed_file.read_text())
            logger.info("Loaded speed results for %d models", len(speed_data))
        except Exception as e:
            logger.warning("Could not load speed results: %s", e)

    for m in models:
        mid = m["id"]
        if mid in speed_data and "inference_ms" in speed_data[mid]:
            m["inference_ms"] = speed_data[mid]["inference_ms"]
            m["fps"]          = speed_data[mid]["fps"]

    return {
        "_note":         f"✓ {real_count}/{len(MODEL_META)} models — {plots_count} plots loaded",
        "_real_count":   real_count,
        "_has_speed":    bool(speed_data),
        "models":        models,
        "training_config": {"hardware": "Google Colab T4", "img_size": 640},
    }
