# Répartition du travail

Objectif : les deux membres doivent toucher à la fois IA, développement et sécurité.

## Membre A

### IA / Training
- Finaliser YOLOv8n déjà entraîné.
- Entraîner YOLOv8s.
- Lancer une première comparaison YOLOv8n vs YOLOv8s.
- Sauvegarder `best.pt`, `last.pt`, `results.png`, `confusion_matrix.png`.

### Développement
- Créer les scripts `predict_image.py`, `predict_video.py`.
- Préparer les exemples d'entrée : image drone, image sans drone, vidéo drone, vidéo sans drone.

### Sécurité / Privacy
- Écrire la politique GitHub : ne pas pousser dataset, modèles lourds, clés API.
- Ajouter `.gitignore`.
- Documenter le risque de faux positifs avec `conf=0.25`.

## Membre B

### IA / Training
- Entraîner YOLO11n et YOLO11s.
- Tester YOLO26n et YOLO26s si Ultralytics les supporte dans Colab.
- Exporter les métriques dans `metrics.csv`.

### Développement
- Développer backend FastAPI.
- Développer frontend Leaflet.
- Intégrer la carte du Maroc.

### Sécurité / Privacy
- Ajouter un mode de floutage ou anonymisation.
- Gérer `.env` pour ne jamais exposer les clés.
- Préparer une section Privacy as a Service dans le rapport.

## Travail commun

- Fusionner les résultats dans un tableau.
- Tester tracking ByteTrack.
- Préparer démo finale.
- Préparer slides et rapport.
- Faire une revue croisée du code via Pull Request GitHub.

## Branches GitHub recommandées

```bash
main
dev
ai-training
platform-map
privacy-security
docs-report
```

### Workflow

```bash
git checkout -b ai-training
git add .
git commit -m "Add YOLO training scripts"
git push origin ai-training
```

Puis Pull Request vers `dev`, ensuite merge vers `main`.
