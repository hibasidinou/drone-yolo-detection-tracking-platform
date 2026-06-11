from pathlib import Path
from ultralytics import YOLO
import uuid
import subprocess

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "yolov8n" / "best.pt"

print("Using model path:", MODEL_PATH)
print("Model exists:", MODEL_PATH.exists())

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

model = YOLO(str(MODEL_PATH))


def convert_to_mp4(input_path: Path) -> Path:
    output_path = input_path.with_suffix(".mp4")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path)
    ]

    subprocess.run(cmd, check=True)
    return output_path


def detect_image(file_path: Path, conf: float = 0.5):
    run_name = f"image_{uuid.uuid4().hex[:8]}"

    results = model.predict(
        source=str(file_path),
        conf=conf,
        save=True,
        project=str(OUTPUT_DIR),
        name=run_name
    )

    output_folder = Path(results[0].save_dir)
    output_files = list(output_folder.glob("*"))

    if not output_files:
        raise FileNotFoundError("No output image generated.")

    return output_files[0]


def detect_video(file_path: Path, conf: float = 0.5):
    run_name = f"video_{uuid.uuid4().hex[:8]}"

    results = model.predict(
        source=str(file_path),
        conf=conf,
        save=True,
        stream=True,
        project=str(OUTPUT_DIR),
        name=run_name
    )

    for _ in results:
        pass

    output_folder = OUTPUT_DIR / run_name
    video_files = list(output_folder.glob("*.avi")) + list(output_folder.glob("*.mp4"))

    if not video_files:
        raise FileNotFoundError("No output video generated.")

    output_video = video_files[0]

    if output_video.suffix.lower() == ".avi":
        output_video = convert_to_mp4(output_video)

    return output_video


def track_video(file_path: Path, conf: float = 0.5):
    run_name = f"track_{uuid.uuid4().hex[:8]}"

    results = model.track(
        source=str(file_path),
        tracker="bytetrack.yaml",
        conf=conf,
        save=True,
        stream=True,
        project=str(OUTPUT_DIR),
        name=run_name
    )

    for _ in results:
        pass

    output_folder = OUTPUT_DIR / run_name
    video_files = list(output_folder.glob("*.avi")) + list(output_folder.glob("*.mp4"))

    if not video_files:
        raise FileNotFoundError("No tracking video generated.")

    output_video = video_files[0]

    if output_video.suffix.lower() == ".avi":
        output_video = convert_to_mp4(output_video)

    return output_video