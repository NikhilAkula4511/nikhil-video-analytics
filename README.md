# Video Analytics & Edge AI Demo

A **portfolio-safe** implementation of production patterns from **CCTV / retail video analytics** and **edge wildlife detection**:

- Camera **health checks** (blur, exposure, obstruction heuristics)
- **YOLOv8** object detection and ROI occupancy
- Architecture notes for **Jetson / Qualcomm NPU** edge deployment (~18 FPS targets)

> Uses public sample video only. No client footage or proprietary code.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8)](https://opencv.org/)
[![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-00FFFF)](https://github.com/ultralytics/ultralytics)

---

## Problem

Operations teams need automated CCTV insights:

1. **Camera health** — detect blur, distortion, or obstruction before analytics fail silently  
2. **Object detection** — vehicles, people, or assets in frame  
3. **Occupancy / events** — e.g. parking slot usage over time  
4. **Dashboards & alerts** — SQL-backed metrics and notifications  

This demo implements (1)–(3) on a local video file or webcam.

---

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Ingest]
    CAM[Camera / Video file]
  end
  subgraph process [Processing]
    HEALTH[Health check\nblur / obstruction]
    DET[YOLO detection]
    TRACK[Optional tracking]
  end
  subgraph output [Output]
    CSV[Metrics CSV]
    VIZ[Annotated frames]
  end
  CAM --> HEALTH
  CAM --> DET
  DET --> TRACK
  HEALTH --> CSV
  TRACK --> CSV
  DET --> VIZ
```

---

## Features

| Module | Description |
|--------|-------------|
| `src/health_check.py` | Laplacian variance blur score + frame brightness/obstruction heuristics |
| `src/detect.py` | YOLOv8 vehicle/person detection on video or webcam |
| `src/occupancy.py` | Region-based occupancy count from detections |
| `configs/default.yaml` | Thresholds, model name, ROI polygons |

---

## Tech stack

- **Python 3.10+**
- **OpenCV** — frame I/O and image metrics  
- **Ultralytics YOLOv8** — detection  
- **NumPy / pandas** — metrics export  
- *(Production)* MySQL, Plotly, Linux services, DeepSORT — see [docs/PRODUCTION_NOTES.md](docs/PRODUCTION_NOTES.md)

---

## Quick start

```bash
git clone https://github.com/NikhilAkula4511/nikhil-video-analytics.git
cd nikhil-video-analytics
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Camera health check

```bash
python -m src.health_check --source data/sample.mp4 --output reports/health.csv
```

### 2. Object detection (annotate video)

```bash
python -m src.detect --source data/sample.mp4 --output outputs/annotated.mp4
```

### 3. Parking-style occupancy

```bash
python -m src.occupancy --source data/sample.mp4 --config configs/default.yaml
```

Place any `.mp4` in `data/` (not included — use your own dashcam or [sample highway video](https://www.pexels.com/search/videos/traffic/)).

---

## Sample results

| Metric | Demo target |
|--------|-------------|
| Health check | Per-frame blur score + `healthy` / `degraded` flag |
| Detection | Bounding boxes for `car`, `person` (COCO classes) |
| Occupancy | Count of detections inside configured ROI |

Add a GIF under `assets/demo.gif` after your first run for recruiters.

---

## Project structure

```
video-analytics-demo/
├── configs/default.yaml
├── data/                 # add your sample videos (gitignored)
├── docs/PRODUCTION_NOTES.md
├── outputs/              # annotated video (gitignored)
├── reports/              # CSV metrics (gitignored)
├── requirements.txt
└── src/
    ├── health_check.py
    ├── detect.py
    └── occupancy.py
```

---

## Author

**Nikhil Akula** — Data Analyst  
[LinkedIn](https://www.linkedin.com/in/akula-nikhil/) · [GitHub](https://github.com/nikhil4511)

**Experience alignment:** Fortune Softtech — YOLOv8, DeepSORT, MediaPipe, ResNet blur detection; People Tech — edge YOLOv8 on Jetson/NPU, Grounding DINO + SAM annotation pipelines.

---

## License

MIT — see [LICENSE](LICENSE).
