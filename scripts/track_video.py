"""
Track drones with ByteTrack and export simulated Morocco map positions.

Example:
python scripts/track_video.py --model models/best_yolov8n.pt --source data/drone_video.mp4 --conf 0.5
"""

import argparse
import json
from pathlib import Path
from ultralytics import YOLO


def bbox_to_morocco_latlon(x_center_norm: float, y_center_norm: float):
    """
    Convert normalized image position to an approximate simulated coordinate in Morocco.
    This is NOT real GPS. It is only for visualization on a map.

    Morocco approximate display box:
    lat: 21.0 to 36.0
    lon: -17.0 to -1.0
    """
    lat_min, lat_max = 21.0, 36.0
    lon_min, lon_max = -17.0, -1.0

    lon = lon_min + x_center_norm * (lon_max - lon_min)
    lat = lat_max - y_center_norm * (lat_max - lat_min)
    return round(lat, 6), round(lon, 6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--out_json", default="outputs/tracks_morocco.json")
    args = parser.parse_args()

    model = YOLO(args.model)

    results = model.track(
        source=args.source,
        tracker="bytetrack.yaml",
        conf=args.conf,
        save=True,
        stream=True,
        persist=True,
    )

    track_points = []
    frame_idx = 0

    for r in results:
        frame_idx += 1
        h, w = r.orig_shape

        if r.boxes is None or r.boxes.xyxy is None:
            continue

        ids = r.boxes.id
        boxes = r.boxes.xyxy

        if ids is None:
            continue

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = [float(v) for v in box]
            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
            lat, lon = bbox_to_morocco_latlon(cx, cy)

            track_points.append({
                "frame": frame_idx,
                "track_id": int(track_id.item()),
                "lat": lat,
                "lon": lon,
                "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            })

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(track_points, indent=2), encoding="utf-8")

    print("Tracking completed.")
    print(f"Map JSON saved to: {out_path}")
    print("Check runs/detect/track* for output video.")


if __name__ == "__main__":
    main()
