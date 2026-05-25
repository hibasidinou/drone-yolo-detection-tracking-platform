from pathlib import Path

def main():
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception:
        print("Not running inside Google Colab or Drive already mounted.")

    from ultralytics import YOLO

    base_dir = Path("/content/drive/MyDrive/drone_yolo_results/yolov8n_10epochs")
    best_model = base_dir / "best.pt"
    last_model = base_dir / "last.pt"

    print("Checking saved files...")
    print("Best model:", best_model, "exists =", best_model.exists())
    print("Last model:", last_model, "exists =", last_model.exists())

    if best_model.exists():
        model = YOLO(str(best_model))
        print("YOLOv8n model loaded successfully.")
        print("Use this path in other scripts:")
        print(best_model)
    else:
        print("best.pt not found. Check your Google Drive folder.")

if __name__ == "__main__":
    main()