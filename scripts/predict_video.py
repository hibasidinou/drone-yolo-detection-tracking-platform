"""
Predict drones frame-by-frame on video.

Example:
python scripts/predict_video.py --model models/best_yolov8n.pt --source data/drone_video.mp4 --conf 0.5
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
    results = model.predict(source=args.source, conf=args.conf, save=True, stream=True)

    for _ in results:
        pass

    print("Video prediction completed.")
    print("Check runs/detect/predict* for output.")


if __name__ == "__main__":
    main()
