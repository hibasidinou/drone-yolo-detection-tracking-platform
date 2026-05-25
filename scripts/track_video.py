from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser(description="Run YOLO + ByteTrack tracking on a video.")
    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--source", required=True, help="Path to video")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="track_video")
    args = parser.parse_args()

    model = YOLO(args.model)

    results = model.track(
        source=args.source,
        tracker=args.tracker,
        conf=args.conf,
        save=True,
        stream=True,
        device=args.device,
        project=args.project,
        name=args.name
    )

    first_id_printed = False

    for r in results:
        if not first_id_printed and r.boxes is not None and r.boxes.id is not None:
            print("Tracking IDs example:", r.boxes.id)
            first_id_printed = True

    print("Video tracking completed.")
    print("Check the output folder:", f"{args.project}/{args.name}")

if __name__ == "__main__":
    main()