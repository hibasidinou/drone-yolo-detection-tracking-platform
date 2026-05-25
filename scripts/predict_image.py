"""
Predict drones on one image or folder of images.

Example:
python scripts/predict_image.py --model models/best_yolov8n.pt --source data/drone_img.png --conf 0.5
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.predict(source=args.source, conf=args.conf, save=True)
    print(f"Prediction saved to: {results[0].save_dir}")


if __name__ == "__main__":
    main()
