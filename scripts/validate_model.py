from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser(description="Validate YOLO model and generate plots.")
    parser.add_argument("--model", required=True, help="Path to trained best.pt")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="val_run")
    args = parser.parse_args()

    model = YOLO(args.model)

    metrics = model.val(
        data=args.data,
        plots=True,
        device=args.device,
        project=args.project,
        name=args.name
    )

    print(metrics)

if __name__ == "__main__":
    main()