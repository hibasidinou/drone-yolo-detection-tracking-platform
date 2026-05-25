# DroneGuard Morocco — Détection, Tracking et Visualisation de Drones

Plateforme IA pour détecter et tracker des drones dans des images/vidéos, comparer plusieurs modèles YOLO, visualiser une trajectoire simulée sur une carte du Maroc et ajouter une couche Privacy as a Service.

## Objectifs

- Entraîner plusieurs modèles YOLO sur un dataset Roboflow de drones.
- Comparer les performances : precision, recall, mAP50, mAP50-95, vitesse d'inférence.
- Tester la détection sur image et vidéo.
- Ajouter le tracking avec ByteTrack.
- Visualiser la trajectoire simulée sur une carte du Maroc.
- Ajouter une option de floutage privacy sur les sorties vidéo.

## Modèles prévus

- YOLOv8n
- YOLOv8s
- YOLO11n
- YOLO11s
- YOLO26n
- YOLO26s

> Si YOLO26 n'est pas reconnu dans Colab, exécuter : `pip install -U ultralytics`.

## Structure

```text
drone-yolo-morocco-platform/
│
├── notebooks/
│   └── README.md
│
├── scripts/
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── predict_image.py
│   ├── predict_video.py
│   ├── track_video.py
│   ├── convert_video.py
│   └── colab_recovery.py
│
├── backend/
│   ├── app.py
│   ├── detector.py
│   └── README.md
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── docs/
│   ├── architecture.md
│   ├── task_distribution.md
│   └── experiment_plan.md
│
├── models/
│   └── README.md
│
├── outputs/
│   └── README.md
│
├── data/
│   └── README.md
│
├── requirements.txt
├── .env.example
└── .gitignore
```

## Installation locale

```bash
git clone https://github.com/YOUR_USERNAME/drone-yolo-morocco-platform.git
cd drone-yolo-morocco-platform
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Entraînement dans Colab

Dans Colab, utiliser le dataset Roboflow exporté en YOLOv8, puis lancer :

```bash
python scripts/train_models.py --data /content/Drones-1/data.yaml --models yolov8n.pt yolov8s.pt yolo11n.pt yolo11s.pt yolo26n.pt yolo26s.pt --epochs 10 --imgsz 640
```

Pour un test rapide :

```bash
python scripts/train_models.py --data /content/Drones-1/data.yaml --models yolov8n.pt --epochs 10 --imgsz 640
```

## Prédiction image

```bash
python scripts/predict_image.py --model models/best_yolov8n.pt --source data/drone_img.png --conf 0.5
```

## Prédiction vidéo

```bash
python scripts/predict_video.py --model models/best_yolov8n.pt --source data/drone_video.mp4 --conf 0.5
```

## Tracking vidéo

```bash
python scripts/track_video.py --model models/best_yolov8n.pt --source data/drone_video.mp4 --conf 0.5
```

Le script génère aussi un fichier JSON avec les positions simulées pour la carte du Maroc.

## Backend FastAPI

```bash
cd backend
uvicorn app:app --reload
```

Interface API :

```text
http://127.0.0.1:8000/docs
```

## Frontend

Ouvrir :

```text
frontend/index.html
```

La carte Leaflet est centrée sur le Maroc et peut afficher les positions simulées du drone.

## Fichiers à ne PAS pousser sur GitHub

- Dataset complet
- Vidéos lourdes
- `best.pt`, `last.pt`, `.onnx`, `.engine`
- Clé API Roboflow
- Dossier `runs/`

Mettre les modèles entraînés dans Google Drive, puis ajouter le lien dans `models/README.md`.
