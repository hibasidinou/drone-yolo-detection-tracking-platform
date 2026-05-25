"""
Evaluate trained YOLO models and export metrics to CSV.

Example:
python scripts/evaluate_models.py --data /content/Drones-1/data.yaml --weights models/best_yolov8n.pt models/best_yolov8s.pt --out outputs/metrics.csv
"""

import argparse
from pathlib import Path
import pandas as pd
from ultralytics import YOLO


def evaluate(weight_path: str, data_yaml: str):
    model = YOLO(weight_path)
    metrics = model.val(data=data_yaml)

    row = {
        "model": Path(weight_path).stem,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    }
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--out", default="outputs/metrics.csv")
    args = parser.parse_args()

    rows = []
    for w in args.weights:
        try:
            rows.append(evaluate(w, args.data))
        except Exception as e:
            print(f"Failed to evaluate {w}: {e}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df)
    print(f"Saved metrics to {args.out}")


if __name__ == "__main__":
    main()
