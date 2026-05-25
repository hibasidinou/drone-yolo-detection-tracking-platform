# Architecture du projet

```text
Dataset Roboflow Drones
        ↓
Google Colab
        ↓
Training YOLOv8 / YOLO11 / YOLO26
        ↓
best.pt / metrics / graphs
        ↓
FastAPI Backend
        ↓
Detection / Tracking avec ByteTrack
        ↓
JSON de trajectoire simulée
        ↓
Frontend + Leaflet Map Morocco
        ↓
Privacy Layer
```

## Composants

### 1. Dataset

Dataset de drones exporté depuis Roboflow en format YOLOv8.

### 2. Modèles YOLO

Comparaison scientifique entre versions nano et small.

### 3. Tracking

ByteTrack donne un identifiant stable au drone dans la vidéo.

### 4. Carte du Maroc

La position réelle GPS n'est pas disponible dans les vidéos. On utilise donc une simulation basée sur la position du drone dans l'image.

### 5. Privacy as a Service

Module prévu :
- floutage des zones sensibles
- anonymisation des vidéos de démonstration
- non-stockage des données privées
- exclusion des fichiers sensibles de GitHub
