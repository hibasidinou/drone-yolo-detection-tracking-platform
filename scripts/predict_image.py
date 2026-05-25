from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser(description="Run YOLO prediction on an image.")
    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--source", required=True, help="Path to image")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="predict_image")
    args = parser.parse_args()

    model = YOLO(args.model)

    results = model.predict(
        source=args.source,
        conf=args.conf,
        save=True,
        device=args.device,
        project=args.project,
        name=args.name
    )

    print("Prediction completed.")
    print("Results saved to:", results[0].save_dir)

if __name__ == "__main__":
    main()