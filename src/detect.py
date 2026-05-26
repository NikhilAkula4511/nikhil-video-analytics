"""YOLOv8 detection on video — portfolio demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def run_detection(
    source: str | int,
    model_name: str = "yolov8n.pt",
    confidence: float = 0.35,
    output_path: str | None = "outputs/annotated.mp4",
    max_frames: int | None = 200,
) -> None:
    model = YOLO(model_name)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {source}")

    writer = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(frame, conf=confidence, verbose=False)
        annotated = results[0].plot()

        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            if writer is None:
                h, w = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out), fourcc, 20.0, (w, h))
            writer.write(annotated)

        idx += 1
        if max_frames and idx >= max_frames:
            break

    cap.release()
    if writer:
        writer.release()
    print(f"Detection complete. Frames: {idx}. Output: {output_path or 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/sample.mp4")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--output", default="outputs/annotated.mp4")
    parser.add_argument("--max-frames", type=int, default=200)
    args = parser.parse_args()

    source: str | int = args.source
    if str(source).isdigit():
        source = int(source)

    run_detection(
        source,
        model_name=args.model,
        confidence=args.confidence,
        output_path=args.output,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
