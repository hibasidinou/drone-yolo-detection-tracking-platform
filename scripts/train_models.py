from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser(description="Train YOLO model on drone dataset.")
    parser.add_argument("--model", required=True, help="YOLO weights, e.g. yolov8s.pt or yolo11n.pt")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="0 for GPU, cpu for CPU")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="train_run")
    args = parser.parse_args()

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=True,
        project=args.project,
        name=args.name
    )

if __name__ == "__main__":
    main()