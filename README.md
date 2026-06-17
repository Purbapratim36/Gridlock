# VisionTraffic — Real-Time Traffic Violation Detection Pipeline

> A live computer-vision pipeline that detects traffic violations (red-light
> running, helmetless riding), reads license plates via multi-frame OCR with
> blur-robust voting, and automatically deducts fines from a synthetic
> database — all in real time from a laptop webcam.

---

## Architecture

```
Webcam / Video File
        │
        ▼
┌──────────────────────────────────────┐
│  YOLO11n (Ultralytics)               │  → Detects people, cars, bikes,
│  + ByteTrack (supervision)           │    motorcycles, buses, trucks
└──────────┬───────────────────────────┘  → Persistent track IDs
           │
           ▼
    For each tracked vehicle:
           │
           ├── Two-wheeler + nearby rider?
           │   └── Head crop → Helmet heuristic → NO_HELMET violation
           │
           ├── Centroid crosses stop line while signal is RED?
           │   └── RED_LIGHT violation
           │
           └── On any violation:
               ├── Crop vehicle region → contour-based plate localisation
               ├── Buffer last 10 plate crops
               ├── Score by Laplacian sharpness → pick top 3
               ├── EasyOCR on each → character-wise majority vote
               ├── lookup_by_plate() for real-time display
               ├── If confidence ≥ 0.6 → process_violation() → deduct balance
               └── If confidence < 0.6 → log to needs_review (no auto-fine)
```

---

## Setup

```bash
# Install dependencies
pip install ultralytics supervision easyocr opencv-python numpy

# The backend database (vision_traffic_mvp.db) and db_helpers.py
# must exist in the PARENT directory of this folder.
```

> **Note:** EasyOCR downloads ~100 MB of models on first run.

---

## Usage

```bash
# Live webcam (default)
python cv_pipeline.py

# Pre-recorded video (loops automatically)
python cv_pipeline.py --replay path/to/video.mp4

# Demonstrate blur-robustness (the key differentiator!)
python cv_pipeline.py --demo-blur

# Print 20 sample plates from the DB for making physical props
python cv_pipeline.py --print-plates

# Force CPU inference (no CUDA)
python cv_pipeline.py --no-gpu

# Custom camera ID for idempotency keys
python cv_pipeline.py --camera-id CAM_02
```

---

## Key Controls

| Key | Action                                          |
|-----|-------------------------------------------------|
| `r` | Set traffic signal to **RED**                   |
| `g` | Set traffic signal to **GREEN**                 |
| `c` | Re-calibrate stop line (click two points)       |
| `d` | Toggle demo-blur comparison panel               |
| `q` | Quit                                            |

---

## Stop-Line Calibration

On first run (or when pressing `c`), the pipeline pauses and shows the
live frame. **Click two points** to define the stop line, then press
**ENTER** to confirm. Coordinates are saved to `stop_line_config.json`
in the parent directory for subsequent runs.

---

## Preparing Plate Props

Run:

```bash
python cv_pipeline.py --print-plates
```

This prints 20 random license plates from the database along with their
owner names and balances. **Print these on paper** (large font, high
contrast) and use them as physical props in front of the webcam during
the demo.

---

## The Demo-Blur Feature (Core Differentiator)

The `--demo-blur` flag enables a bottom panel showing:

| Left Side                      | Right Side                        |
|--------------------------------|-----------------------------------|
| Blurriest frame from buffer    | Top-3 sharpest frames             |
| Naive single-frame OCR result  | Majority-voted OCR result         |
| ❌ Garbled / incorrect text    | ✅ Correct plate recovered        |

This visually proves that the multi-frame sharpness-selection + voting
pipeline is far more robust to motion blur than naive single-frame OCR.

**How it works internally:**

1. Buffer the last 10 plate crops per tracked object
2. Score each with `cv2.Laplacian(gray, cv2.CV_64F).var()` (sharpness)
3. Select the 3 sharpest crops
4. Run EasyOCR on each
5. Character-wise majority vote across the 3 results
6. Scale confidence by inter-result agreement ratio

---

## What's Simulated vs. Real

| Component                      | Status          | Notes                                        |
|--------------------------------|-----------------|----------------------------------------------|
| **Object detection**           | ✅ Real         | YOLO11n pretrained on COCO                   |
| **Multi-object tracking**      | ✅ Real         | ByteTrack via `supervision` library          |
| **Plate OCR (sharpness+vote)** | ✅ Real         | Core hackathon differentiator                |
| **Fine processing / DB**       | ✅ Real         | Atomic SQLite with idempotency               |
| **Helmet detection**           | 🟡 Heuristic   | HSV colour analysis on head crop             |
| **Plate localisation**         | 🟡 Heuristic   | Contour + aspect-ratio filtering             |
| **Traffic signal**             | 🟡 Manual       | Press `r` / `g` keys to simulate             |
| **Stop line**                  | 🟡 Manual       | Click-to-calibrate on first frame            |
| **Camera**                     | ❓ Stand-in     | Laptop webcam simulates fixed CCTV           |
| **Database records**           | 🟡 Synthetic    | 5,000 Faker-generated Indian records         |

---

## File Structure

| File                 | Lines | Purpose                                              |
|----------------------|-------|------------------------------------------------------|
| `cv_pipeline.py`     | ~380  | Main loop: capture → detect → track → overlay        |
| `detectors.py`       | ~230  | YOLO wrapper, ByteTrack, helmet & plate heuristics   |
| `plate_ocr.py`       | ~270  | Sharpness scoring, crop buffer, OCR, majority vote   |
| `violation_logic.py` | ~210  | Stop-line crossing, helmet check, DB integration     |
| `config.py`          | ~80   | Constants, COCO class IDs, parent-dir imports        |
| `requirements.txt`   | 5     | Python dependencies                                  |

---

## Fine Schedule

| Violation     | Fine Amount |
|---------------|-------------|
| Red Light     | ₹1,500      |
| No Helmet     | ₹1,000      |

---

## Known Limitations

- **Helmet detection** is a colour heuristic, not a trained classifier —
  may produce false positives/negatives depending on lighting and clothing.
- **Plate localisation** uses contour analysis, not a dedicated plate
  detector — works best with clearly visible, well-lit plates.
- **OCR accuracy** depends on plate print quality, camera resolution,
  and distance. The allowed character set is English alphanumeric only.
- **Webcam** resolution and frame rate affect detection range and
  tracking stability.
- **Single-threaded** — YOLO inference and OCR run on the same thread.
  FPS will vary with hardware (GPU recommended).

---

## Idempotency

Every violation event gets a deterministic key:

```
{camera_id}_{track_id}_{violation_type}_{frame_number}
```

The backend's `process_violation()` checks this key against the
`violations` table before processing. This prevents **double-charging**
if the same event is processed twice.
