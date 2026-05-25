import json
from pathlib import Path
from ultralytics import YOLO


def bbox_to_morocco_latlon(x_center_norm: float, y_center_norm: float):
    lat_min, lat_max = 21.0, 36.0
    lon_min, lon_max = -17.0, -1.0
    lon = lon_min + x_center_norm * (lon_max - lon_min)
    lat = lat_max - y_center_norm * (lat_max - lat_min)
    return round(lat, 6), round(lon, 6)


class DroneDetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def predict_video(self, source: str, conf: float = 0.5):
        results = self.model.predict(source=source, conf=conf, save=True, stream=True)
        for _ in results:
            pass
        return {"status": "completed", "message": "Prediction finished. Check runs/detect/predict*."}

    def track_video(self, source: str, conf: float = 0.5, out_json: str = "outputs/latest_tracks_morocco.json"):
        results = self.model.track(
            source=source,
            tracker="bytetrack.yaml",
            conf=conf,
            save=True,
            stream=True,
            persist=True,
        )

        points = []
        frame_idx = 0

        for r in results:
            frame_idx += 1
            h, w = r.orig_shape
            if r.boxes is None or r.boxes.id is None:
                continue

            for box, tid in zip(r.boxes.xyxy, r.boxes.id):
                x1, y1, x2, y2 = [float(v) for v in box]
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                lat, lon = bbox_to_morocco_latlon(cx, cy)

                points.append({
                    "frame": frame_idx,
                    "track_id": int(tid.item()),
                    "lat": lat,
                    "lon": lon,
                    "bbox": [x1, y1, x2, y2],
                })

        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(points, indent=2), encoding="utf-8")

        return {"status": "completed", "map_json": str(out_path), "points": len(points)}
