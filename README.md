# Object Counting by Line

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/YOLO-v8%20%2F%20v9-00FFFF?style=flat-square" alt="YOLO" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/Shapely-Geometry-2EA44F?style=flat-square" alt="Shapely" />
</p>

Real-time video object detection, multi-object tracking, and directional line-crossing counting using **YOLO** (`ultralytics` / `yolov9`), **OpenCV**, and a custom `ObjectCounter` implementation built on **Shapely** geometry.

---

## Pipeline Architecture

```mermaid
flowchart LR
  A["Input Video Stream (cv2.VideoCapture)"] --> B["YOLO Detection & Tracking (model.track, persist=True)"]
  B --> C["Custom ObjectCounter (src/solutions/object_counter.py)"]
  C --> D["Shapely Line-Crossing Check (reg_pts)"]
  D --> E["Annotated Output Video (result/result_<name>.mp4)"]
  D --> F["Per-Frame Track Logs (logs/<name>.txt)"]
```

---

## Key Features

- **Persistent Object Tracking**: Runs frame-by-frame object detection and ID tracking via `model.track(..., persist=True)` filtered by target class IDs (e.g., `person`).
- **Configurable Counting Line**: Uses `src/solutions/object_counter.py` with `shapely` `LineString` / `Polygon` geometry to track `in` and `out` crossings across `reg_pts`.
- **Visual & Structured Outputs**: Saves annotated videos with bounding boxes, track trails, and live counts to `result/result_<name>.mp4`, alongside per-frame detection logs in `logs/<name>.txt`.
- **Notebook Demo**: Includes `demo.ipynb` for interactive experimentation and visualization.

---

## Repository Structure

```text
Object-Counting-by-Line/
├── config/
│   └── value.yaml             # Configuration file
├── logs/                      # Sample per-frame tracking & detection logs
├── src/
│   ├── solutions/
│   │   └── object_counter.py  # Custom ObjectCounter (line/region counting & rendering)
│   └── utils.py               # Utility helpers
├── yolov9/                    # YOLOv9 model, dataloader, and plotting modules
├── demo.ipynb                 # Interactive demo notebook
└── inference.py               # Video line-counting inference script
```

---

## Installation & Usage

### 1. Install Dependencies

```bash
pip install ultralytics opencv-python torch shapely>=2.0.0
```

### 2. Prepare Weights & Output Folders

Ensure your YOLO weights (e.g., `model/yolov8n.pt` as referenced in `inference.py`) and output directories (`logs/`, `result/`) exist before running inference.

### 3. Run Inference

```bash
python inference.py
```

When prompted (`Path of image:`), enter the path to your input video file. The script tracks target classes across the configured counting line (`line_points = [(480, 200), (900, 180)]`), logs frame detections to `logs/<video_name>.txt`, and writes the annotated video to `result/result_<video_name>.mp4`.
