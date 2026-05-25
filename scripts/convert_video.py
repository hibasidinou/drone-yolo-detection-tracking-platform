"""
Convert AVI outputs to browser-compatible MP4.

Example:
python scripts/convert_video.py --input runs/detect/predict/drone_video.avi --output outputs/drone_video_result.mp4
"""

import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cmd = [
        "ffmpeg", "-y",
        "-i", args.input,
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        args.output,
    ]

    subprocess.run(cmd, check=True)
    print(f"Converted video saved to {args.output}")


if __name__ == "__main__":
    main()
