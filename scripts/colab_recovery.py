"""
Colab recovery cell/script.

Use this after losing a Colab session.
Copy the important parts into a Colab cell.
"""

# Install
# !pip install ultralytics roboflow lap -q

# Mount Drive
# from google.colab import drive
# drive.mount('/content/drive')

from ultralytics import YOLO

BEST_MODEL_PATH = "/content/drive/MyDrive/drone_yolo_results/best_yolov8n.pt"
LAST_MODEL_PATH = "/content/drive/MyDrive/drone_yolo_results/last_yolov8n.pt"

model = YOLO(BEST_MODEL_PATH)
print("Model loaded.")

# Example image:
# model.predict(source="/content/drone_img.png", conf=0.5, save=True)

# Example video:
# results = model.predict(source="/content/drone_video.mp4", conf=0.5, save=True, stream=True)
# for r in results:
#     pass

# Example tracking:
# results = model.track(source="/content/drone_video.mp4", tracker="bytetrack.yaml", conf=0.5, save=True, stream=True)
# for r in results:
#     pass
