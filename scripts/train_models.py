"""
Train multiple YOLO models on the drone dataset.

Example:
python scripts/train_models.py --data /content/Drones-1/data.yaml --models yolov8n.pt yolov8s.pt yolo11n.pt yolo11s.pt yolo26n.pt yolo26s.pt --epochs 10 --imgsz 640
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def train_one(model_name: str, data_yaml: str, epochs: int, imgsz: int, batch: int, device: str):
    run_name = model_name.replace(".pt", "").replace("/", "_")
    print(f"\n========== Training {model_name} ==========")
    model = YOLO(model_name)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=True,
        project="runs/train",
        name=run_name,
        exist_ok=True,
    )

    print(f"Finished training {model_name}")
    print(f"Results saved under runs/train/{run_name}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "yolo11s.pt", "yolo26n.pt", "yolo26s.pt"],
        help="YOLO pretrained weights to train",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="0 for GPU, cpu for CPU")
    args = parser.parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(f"data.yaml not found: {args.data}")

    for m in args.models:
        try:
            train_one(m, args.data, args.epochs, args.imgsz, args.batch, args.device)
        except Exception as e:
            print(f"\nWARNING: Training failed for {m}")
            print(f"Reason: {e}")
            print("If this is YOLO26, update Ultralytics with: pip install -U ultralytics")


if __name__ == "__main__":
    main()
