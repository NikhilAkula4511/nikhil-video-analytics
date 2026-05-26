"""CCTV-style camera health checks: blur and exposure heuristics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def blur_score(gray: np.ndarray) -> float:
    """Laplacian variance — higher usually means sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def classify_frame(
    score: float,
    mean_brightness: float,
    dark_ratio: float,
    blur_threshold: float,
    brightness_min: float,
    brightness_max: float,
    obstruction_dark_ratio: float,
) -> str:
    if score < blur_threshold:
        return "degraded"
    if mean_brightness < brightness_min or mean_brightness > brightness_max:
        return "degraded"
    if dark_ratio > obstruction_dark_ratio:
        return "degraded"
    return "healthy"


def analyze_video(
    source: str | int,
    blur_threshold: float = 80.0,
    brightness_min: float = 25.0,
    brightness_max: float = 230.0,
    obstruction_dark_ratio: float = 0.85,
    max_frames: int | None = 300,
) -> list[dict]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    rows: list[dict] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = blur_score(gray)
        mean_b = float(gray.mean())
        dark_ratio = float((gray < 30).mean())
        status = classify_frame(
            score,
            mean_b,
            dark_ratio,
            blur_threshold,
            brightness_min,
            brightness_max,
            obstruction_dark_ratio,
        )
        rows.append(
            {
                "frame": idx,
                "blur_score": round(score, 2),
                "brightness": round(mean_b, 2),
                "dark_ratio": round(dark_ratio, 4),
                "status": status,
            }
        )
        idx += 1
        if max_frames and idx >= max_frames:
            break

    cap.release()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Camera health check on video")
    parser.add_argument("--source", default="0", help="Video path or camera index (0)")
    parser.add_argument("--output", default="reports/health.csv")
    parser.add_argument("--blur-threshold", type=float, default=80.0)
    args = parser.parse_args()

    source: str | int = args.source
    if str(source).isdigit():
        source = int(source)

    rows = analyze_video(source, blur_threshold=args.blur_threshold)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["frame", "blur_score", "brightness", "dark_ratio", "status"]
        )
        writer.writeheader()
        writer.writerows(rows)

    healthy = sum(1 for r in rows if r["status"] == "healthy")
    print(f"Processed {len(rows)} frames -> {out}")
    print(f"Healthy: {healthy}/{len(rows)} ({100 * healthy / max(len(rows), 1):.1f}%)")


if __name__ == "__main__":
    main()
