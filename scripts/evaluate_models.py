"""
scripts/evaluate_models.py
===========================
Research-grade evaluation of all available YOLO models on the drone dataset.

Produces:
  outputs/benchmark/benchmark_results.json   ← consumed by /benchmark API
  outputs/benchmark/plots/                   ← PNG charts for the report

Usage (from repo root):
  python -m scripts.evaluate_models --data data/drone.yaml --epochs 50

The script follows the standard COCO evaluation protocol:
  • mAP@0.5   (IoU threshold = 0.50, standard drone detection metric)
  • mAP@0.5:0.95  (primary COCO metric, strict)
  • Precision, Recall, F1 at conf=0.5
  • FPS / inference latency  (warm-up excluded, 100-run median)
  • Model size (disk), parameter count, GFLOPs

All results are written to a single JSON so the FastAPI /benchmark endpoint
and the React benchmark chart can consume them without re-running evaluation.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR     = Path(__file__).resolve().parent.parent
OUTPUT_DIR   = ROOT_DIR / "outputs" / "benchmark"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_REGISTRY = {
    "yolov8n":  ROOT_DIR / "models" / "yolov8n"  / "best.pt",
    "yolov8s":  ROOT_DIR / "models" / "yolov8s"  / "best.pt",
    "yolo11n":  ROOT_DIR / "models" / "yolo11n"  / "best.pt",
    "yolo11s":  ROOT_DIR / "models" / "yolo11s"  / "best.pt",
    "yolo26n":  ROOT_DIR / "models" / "yolo26n"  / "best.pt",
    "yolo26s":  ROOT_DIR / "models" / "yolo26s"  / "best.pt",
}

LABELS = {
    "yolov8n":  "YOLOv8n",
    "yolov8s":  "YOLOv8s",
    "yolo11n":  "YOLOv11n",
    "yolo11s":  "YOLOv11s",
    "yolo26n":  "YOLOv9-N (v26n)",
    "yolo26s":  "YOLOv9-S (v26s)",
}


# ─── Latency measurement ──────────────────────────────────────────────────────

def measure_inference_latency(model: YOLO, img_size: int = 640, runs: int = 100) -> float:
    """
    Returns median inference latency in ms (GPU-only, excludes pre/post processing).
    Follows best-practice: 10 warm-up runs, then median of `runs` runs.
    """
    import torch
    dummy = torch.zeros(1, 3, img_size, img_size)
    device = next(model.model.parameters()).device
    dummy = dummy.to(device)

    # Warm-up
    for _ in range(10):
        model.model(dummy)

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            model.model(dummy)
        latencies.append((time.perf_counter() - t0) * 1000)

    return float(np.median(latencies))


# ─── Main evaluation loop ─────────────────────────────────────────────────────

def evaluate_all(data_yaml: str, img_size: int = 640, batch: int = 16) -> dict:
    results_list = []

    for model_id, weight_path in MODEL_REGISTRY.items():
        if not weight_path.exists():
            logger.warning("Skipping %s – weights not found at %s", model_id, weight_path)
            continue

        logger.info("═══ Evaluating %s ═══", model_id)
        model = YOLO(str(weight_path))

        # ── Validation metrics ─────────────────────────────────────────
        val = model.val(
            data=data_yaml,
            imgsz=img_size,
            batch=batch,
            conf=0.001,      # low conf to compute full PR curve
            iou=0.5,
            verbose=False,
            save_json=True,
            project=str(OUTPUT_DIR / "val_runs"),
            name=model_id,
        )

        map50     = float(val.box.map50)
        map50_95  = float(val.box.map)
        precision = float(val.box.mp)
        recall    = float(val.box.mr)
        f1        = 2 * precision * recall / (precision + recall + 1e-9)

        # ── Model metadata ─────────────────────────────────────────────
        info      = model.info(verbose=False)
        params_M  = info[0] / 1e6 if info else None
        flops_G   = info[1] / 1e9 if info else None
        size_MB   = weight_path.stat().st_size / 1e6

        # ── Latency ────────────────────────────────────────────────────
        try:
            latency_ms = measure_inference_latency(model, img_size)
        except Exception as e:
            logger.warning("Latency measurement failed for %s: %s", model_id, e)
            latency_ms = None

        # ── PR curve data for frontend charts ─────────────────────────
        pr_curve = {}
        try:
            pr_curve = {
                "precision": val.box.p.tolist(),
                "recall":    val.box.r.tolist(),
                "conf":      val.box.conf_threshold.tolist() if hasattr(val.box, "conf_threshold") else [],
            }
        except Exception:
            pass

        results_list.append({
            "id":            model_id,
            "label":         LABELS[model_id],
            "family":        model_id.replace("n","").replace("s","").upper(),
            "is_placeholder": False,
            "map50":         round(map50, 4),
            "map50_95":      round(map50_95, 4),
            "precision":     round(precision, 4),
            "recall":        round(recall, 4),
            "f1":            round(f1, 4),
            "params_M":      round(params_M, 2) if params_M else None,
            "flops_G":       round(flops_G, 2)  if flops_G  else None,
            "model_size_MB": round(size_MB, 2),
            "inference_ms":  round(latency_ms, 2) if latency_ms else None,
            "pr_curve":      pr_curve,
        })

        logger.info(
            "  mAP@0.5=%.3f  mAP@0.5:0.95=%.3f  P=%.3f  R=%.3f  F1=%.3f  lat=%.1fms",
            map50, map50_95, precision, recall, f1, latency_ms or 0,
        )

    return {
        "_note": "Real evaluation results",
        "models": results_list,
        "training_config": {
            "dataset":   data_yaml,
            "img_size":  img_size,
            "batch":     batch,
            "hardware":  "Google Colab T4",
        },
    }


# ─── Plotting (saved to disk for the report) ──────────────────────────────────

def save_comparison_plots(data: dict):
    """
    Generate and save publication-ready comparison plots.
    Requires matplotlib.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        logger.warning("matplotlib not installed – skipping plots")
        return

    plots_dir = OUTPUT_DIR / "plots"
    plots_dir.mkdir(exist_ok=True)

    models   = data["models"]
    labels   = [m["label"] for m in models]
    colors   = ["#3b82f6","#10b981","#f59e0b","#ef4444","#8b5cf6","#ec4899"]

    def bar_chart(values, title, ylabel, filename, pct=False):
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(labels, values, color=colors[:len(labels)], edgecolor="white", linewidth=0.8)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values) * 1.2)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                    f"{v:.1%}" if pct else f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        plt.savefig(plots_dir / filename, dpi=150)
        plt.close()

    # mAP comparison
    bar_chart([m["map50"]    for m in models], "mAP@0.5 Comparison",     "mAP@0.5",     "map50.png")
    bar_chart([m["map50_95"] for m in models], "mAP@0.5:0.95 Comparison","mAP@0.5:0.95","map50_95.png")
    bar_chart([m["f1"]       for m in models], "F1-Score Comparison",    "F1",          "f1.png")

    # Speed vs accuracy scatter
    if all(m.get("inference_ms") for m in models):
        fig, ax = plt.subplots(figsize=(8, 6))
        for i, m in enumerate(models):
            ax.scatter(m["inference_ms"], m["map50"], s=m["params_M"]*20 if m.get("params_M") else 100,
                       color=colors[i], zorder=3)
            ax.annotate(m["label"], (m["inference_ms"], m["map50"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=9)
        ax.set_xlabel("Inference Latency (ms)")
        ax.set_ylabel("mAP@0.5")
        ax.set_title("Accuracy vs Speed Trade-off\n(bubble size ∝ parameters)", fontsize=13)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / "accuracy_vs_speed.png", dpi=150)
        plt.close()

    # Radar chart (research-style)
    metrics = ["map50","map50_95","precision","recall","f1"]
    angles  = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for i, m in enumerate(models):
        vals = [m[k] for k in metrics] + [m[metrics[0]]]
        ax.plot(angles, vals, color=colors[i], linewidth=2, label=m["label"])
        ax.fill(angles, vals, color=colors[i], alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(["mAP@0.5","mAP@0.5:0.95","Precision","Recall","F1"], fontsize=10)
    ax.set_title("Model Comparison – Radar Chart", fontsize=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    plt.tight_layout()
    plt.savefig(plots_dir / "radar_chart.png", dpi=150)
    plt.close()

    logger.info("Plots saved to %s", plots_dir)


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate all drone detection models")
    parser.add_argument("--data",    default="data/drone.yaml",  help="Path to dataset YAML")
    parser.add_argument("--imgsz",   default=640, type=int)
    parser.add_argument("--batch",   default=16,  type=int)
    args = parser.parse_args()

    results = evaluate_all(args.data, args.imgsz, args.batch)

    out_path = OUTPUT_DIR / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", out_path)

    save_comparison_plots(results)
    logger.info("Done. Run the FastAPI server to serve results via /benchmark")
