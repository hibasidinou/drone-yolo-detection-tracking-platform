# Plan expérimental

## Modèles à comparer

| Modèle | Type | But |
|---|---|---|
| YOLOv8n | nano | baseline rapide |
| YOLOv8s | small | meilleure précision |
| YOLO11n | nano | génération récente rapide |
| YOLO11s | small | génération récente plus précise |
| YOLO26n | nano | test edge/CPU |
| YOLO26s | small | test edge plus précis |

## Métriques

- Precision
- Recall
- mAP50
- mAP50-95
- temps d'inférence
- FPS estimé
- taille modèle
- qualité tracking visuelle

## Tests obligatoires

1. Image avec drone.
2. Image sans drone.
3. Vidéo avec drone.
4. Vidéo sans drone.
5. Tracking avec ByteTrack.
6. Visualisation carte du Maroc.

## Confidence threshold

Tester :
- conf=0.25
- conf=0.5
- conf=0.7

Objectif : montrer l'impact du seuil sur les faux positifs et faux négatifs.
