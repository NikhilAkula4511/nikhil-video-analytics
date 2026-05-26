# Production notes (portfolio context)

This document maps the **demo repo** to patterns used in real CCTV / retail analytics deployments. No client IP or proprietary code is included.

## What the demo covers vs production

| Capability | Demo repo | Typical production stack |
|------------|-----------|---------------------------|
| Camera health | Laplacian blur + brightness heuristics | Same + ticketing when `degraded` persists N frames |
| Detection | YOLOv8n on file/webcam | YOLOv5/v8, Faster R-CNN, MobileNet by scene |
| Tracking | Not implemented | DeepSORT, OC-SORT for collisions / dwell time |
| Storage | CSV exports | MySQL tables, partitioned by camera_id + timestamp |
| Serving | CLI scripts | Linux systemd services, frame queues, &lt;1s SLA per frame |
| Dashboards | — | Plotly / internal ops dashboards |
| Alerts | — | SMS (e.g. provider APIs), SMTP email, mobile push via curl hooks |

## Multi-camera pipeline (conceptual)

1. **Ingest** — RTSP / NVR streams per camera_id  
2. **Health gate** — skip or flag analytics when frame quality is poor  
3. **Inference** — batched GPU inference where available  
4. **Business rules** — ROI occupancy, line crossing, unauthorized parking  
5. **Persist** — append-only events + aggregated rollups in SQL  
6. **Notify** — threshold-based alerts to operations  

## Metrics worth citing in interviews

- Per-frame processing latency (target: sub-second on representative hardware)  
- % frames marked `healthy` per camera per day  
- Storage reduction from preprocessing (resolution, keyframe sampling)  
- Downtime reduction from proactive health monitoring  

## Ethics & privacy

- Use only authorized cameras and retention policies  
- Blur faces in public demos unless you have consent  
- Do not commit real site footage to public GitHub  
