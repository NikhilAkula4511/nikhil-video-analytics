"""Region-of-interest occupancy from YOLO detections."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


def point_in_polygon(px: float, py: float, polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon, (px, py), False) >= 0


def load_config(path: str) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def roi_pixels(frame_shape: tuple[int, ...], norm_poly: list[list[float]]) -> np.ndarray:
    h, w = frame_shape[:2]
    pts = np.array([[int(x * w), int(y * h)] for x, y in norm_poly], dtype=np.int32)
    return pts.reshape((-1, 1, 2))


def run_occupancy(source: str, config_path: str = "configs/default.yaml", max_frames: int = 150) -> None:
    cfg = load_config(config_path)
    model = YOLO(cfg.get("model", "yolov8n.pt"))
    classes = set(cfg.get("detect_classes", [2, 5, 7]))
    conf = cfg.get("confidence", 0.35)
    norm_roi = cfg["occupancy"]["roi_polygon"]

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {source}")

    counts: list[int] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        roi = roi_pixels(frame.shape, norm_roi)
        results = model.predict(frame, conf=conf, verbose=False)
        inside = 0
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id not in classes:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if point_in_polygon(cx, cy, roi):
                inside += 1
        counts.append(inside)
        idx += 1
        if idx >= max_frames:
            break

    cap.release()
    avg = sum(counts) / max(len(counts), 1)
    peak = max(counts) if counts else 0
    print(f"Frames analyzed: {len(counts)}")
    print(f"ROI occupancy — avg: {avg:.2f}, peak: {peak}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/sample.mp4")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-frames", type=int, default=150)
    args = parser.parse_args()
    run_occupancy(args.source, args.config, args.max_frames)


if __name__ == "__main__":
    main()
