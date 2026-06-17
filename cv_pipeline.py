"""
VisionTraffic — Main CV Pipeline
==================================
Real-time traffic violation detection from webcam or video replay.

Usage:
    python cv_pipeline.py                          # Live webcam
    python cv_pipeline.py --replay path/to/vid.mp4 # Pre-recorded
    python cv_pipeline.py --demo-blur              # Blur-robustness demo
    python cv_pipeline.py --print-plates           # Print sample plates for props
    python cv_pipeline.py --no-gpu                 # Force CPU inference

Key controls:
    r  — set signal to RED
    g  — set signal to GREEN
    c  — re-calibrate stop line
    d  — toggle demo-blur panel
    q  — quit
"""

import argparse
import sys
import os
import time
import cv2
import numpy as np

# ── Local imports ──────────────────────────────────────────────────────
from config import (
    get_parent_dir, get_db_path, load_config, save_config,
    VEHICLE_CLASSES, TWO_WHEELER_CLASSES, PERSON_CLASS,
    YOLO_MODEL_PATH, YOLO_CONF_THRESHOLD,
    TOAST_DURATION_FRAMES, HELMET_HEAD_RATIO,
)
from detectors import (
    YOLODetector, ObjectTracker, HelmetClassifier, PlateLocaliser,
    filter_by_class, get_centroids, find_rider_for_vehicle, crop_head_region,
)
from plate_ocr import OCREngine, PlateOCRProcessor, apply_demo_blur
from violation_logic import (
    ViolationTracker, check_red_light, check_no_helmet,
    get_fine_amount, build_idempotency_key, handle_violation,
    lookup_plate_info,
)

# ── Constants ──────────────────────────────────────────────────────────
WINDOW_NAME = "VisionTraffic — Live Feed"
SIGNAL_COLORS = {"RED": (0, 0, 255), "GREEN": (0, 200, 0)}
STOP_LINE_COLOR_RED = (0, 0, 255)
STOP_LINE_COLOR_GREEN = (0, 200, 0)


# ══════════════════════════════════════════════════════════════════════
#  STOP-LINE CALIBRATION (mouse click callback)
# ══════════════════════════════════════════════════════════════════════
class StopLineCalibrator:
    """Lets the user click two points on the video frame to define the stop line."""

    def __init__(self):
        self.points: list[tuple[int, int]] = []
        self.done = False

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and not self.done:
            self.points.append((x, y))
            if len(self.points) >= 2:
                self.done = True

    def calibrate(self, frame: np.ndarray) -> tuple[int, int, int, int] | None:
        """Show frame, wait for two clicks, return (x1, y1, x2, y2)."""
        self.points.clear()
        self.done = False
        win = "Calibrate Stop Line — Click TWO points, then press ENTER"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, self.mouse_callback)

        while True:
            display = frame.copy()
            # Draw instruction text
            cv2.putText(display, "Click TWO points to define the stop line",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(display, f"Points clicked: {len(self.points)}/2",
                        (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Draw clicked points
            for i, pt in enumerate(self.points):
                cv2.circle(display, pt, 8, (0, 255, 0), -1)
                cv2.putText(display, f"P{i+1}", (pt[0]+12, pt[1]-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Draw line if two points
            if len(self.points) >= 2:
                cv2.line(display, self.points[0], self.points[1], (0, 255, 255), 3)
                cv2.putText(display, "Press ENTER to confirm, or click again to redo",
                            (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow(win, display)
            key = cv2.waitKey(30) & 0xFF
            if key == 13 and len(self.points) >= 2:  # ENTER
                break
            if key == 27 or key == ord('q'):  # ESC or q to cancel
                cv2.destroyWindow(win)
                return None
            # Allow re-clicking by resetting if more than 2 points
            if len(self.points) > 2:
                self.points = self.points[-2:]

        cv2.destroyWindow(win)
        return (self.points[0][0], self.points[0][1],
                self.points[1][0], self.points[1][1])


# ══════════════════════════════════════════════════════════════════════
#  OVERLAY DRAWING HELPERS
# ══════════════════════════════════════════════════════════════════════
def draw_signal_indicator(frame: np.ndarray, signal_state: str, frame_count: int):
    """Draw a large traffic signal indicator in the top-right corner."""
    h, w = frame.shape[:2]
    color = SIGNAL_COLORS.get(signal_state, (128, 128, 128))
    cx, cy, radius = w - 60, 60, 35

    # Glow effect
    if signal_state == "RED" and frame_count % 20 < 10:
        cv2.circle(frame, (cx, cy), radius + 8, color, 3)
    cv2.circle(frame, (cx, cy), radius, color, -1)
    cv2.circle(frame, (cx, cy), radius, (255, 255, 255), 2)
    cv2.putText(frame, signal_state, (cx - 22, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)


def draw_stop_line(frame: np.ndarray, stop_line, signal_state: str):
    """Draw the stop line on the frame, colored by signal state."""
    if not stop_line.is_set:
        return
    color = STOP_LINE_COLOR_RED if signal_state == "RED" else STOP_LINE_COLOR_GREEN
    thickness = 3 if signal_state == "RED" else 2
    cv2.line(frame, (stop_line.x1, stop_line.y1),
             (stop_line.x2, stop_line.y2), color, thickness)
    # Label
    mid_x = (stop_line.x1 + stop_line.x2) // 2
    mid_y = (stop_line.y1 + stop_line.y2) // 2
    cv2.putText(frame, "STOP LINE", (mid_x - 45, mid_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def draw_bboxes_and_labels(frame: np.ndarray, detections, class_names: dict):
    """Draw bounding boxes with class labels and track IDs."""
    if detections.xyxy is None or len(detections.xyxy) == 0:
        return
    for i in range(len(detections.xyxy)):
        x1, y1, x2, y2 = detections.xyxy[i].astype(int)
        cls_id = int(detections.class_id[i]) if detections.class_id is not None else -1
        track_id = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
        conf = float(detections.confidence[i]) if detections.confidence is not None else 0

        # Color by class
        colors = {0: (0, 200, 0), 1: (255, 165, 0), 2: (255, 0, 0),
                  3: (0, 255, 255), 5: (255, 0, 255), 7: (128, 128, 255)}
        color = colors.get(cls_id, (200, 200, 200))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"#{track_id} {class_names.get(cls_id, f'cls{cls_id}')} {conf:.2f}"
        # Background for text
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)


def draw_violation_toast(frame: np.ndarray, toasts: list[dict], frame_count: int):
    """Draw flashing violation banners at the top of the frame."""
    if not toasts:
        return
    h, w = frame.shape[:2]
    y_offset = 10

    for toast in toasts:
        age = frame_count - toast['frame_created']
        # Flashing effect: alternate border color
        flash = age % 10 < 5
        vtype = toast.get('type', 'VIOLATION').upper().replace('_', ' ')

        if toast.get('success', True):
            bg_color = (0, 0, 180) if flash else (0, 0, 220)
            border_color = (0, 0, 255) if flash else (0, 100, 255)
        else:
            bg_color = (0, 80, 180) if flash else (0, 100, 200)
            border_color = (0, 120, 255)

        # Banner dimensions
        banner_h = 80
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, y_offset), (w - 10, y_offset + banner_h), bg_color, -1)
        cv2.rectangle(overlay, (10, y_offset), (w - 10, y_offset + banner_h), border_color, 3)
        # Semi-transparent
        alpha = max(0.3, 1.0 - (age / toast['duration']) * 0.5)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Text
        line1 = f"!! {vtype} VIOLATION !!"
        plate = toast.get('plate', '???')
        owner = toast.get('owner_name', 'Unknown')
        line2 = f"Plate: {plate}  |  Owner: {owner}"
        fine = toast.get('fine', 0)
        balance = toast.get('balance', 0)
        line3 = f"Fine: Rs.{fine:,}  |  New Balance: Rs.{balance:,}"

        cv2.putText(frame, line1, (30, y_offset + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, line2, (30, y_offset + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 255, 200), 1)
        cv2.putText(frame, line3, (30, y_offset + 67),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 255), 1)

        y_offset += banner_h + 5


def draw_needs_review(frame: np.ndarray, needs_review: list[dict]):
    """Draw a compact panel of low-confidence plate reads in the bottom-left."""
    if not needs_review:
        return
    h, w = frame.shape[:2]
    panel_w = 350
    line_h = 20
    panel_h = min(len(needs_review) * line_h + 40, 250)
    y_start = h - panel_h - 10

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, y_start), (10 + panel_w, h - 10), (0, 80, 120), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.rectangle(frame, (10, y_start), (10 + panel_w, h - 10), (0, 180, 255), 2)

    cv2.putText(frame, "NEEDS MANUAL REVIEW", (20, y_start + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    for i, item in enumerate(needs_review[-8:]):  # Show last 8
        y = y_start + 40 + i * line_h
        text = f"{item.get('plate','???')} conf:{item.get('confidence',0):.2f} [{item.get('violation_type','')}]"
        cv2.putText(frame, text, (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)


def draw_plate_info(frame: np.ndarray, plate: str, info: dict | None, x: int, y: int):
    """Draw plate lookup info near a bounding box."""
    if not info:
        return
    owner = info.get('full_name', 'Unknown')
    balance = info.get('account_balance', 0)
    text = f"{plate} | {owner} | Rs.{balance:,}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.rectangle(frame, (x, y - th - 4), (x + tw + 6, y + 2), (40, 40, 40), -1)
    cv2.putText(frame, text, (x + 3, y - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 200), 1)


def draw_demo_blur_panel(frame: np.ndarray, comparison: dict | None):
    """Draw demo-blur comparison panel at the bottom of the frame."""
    if comparison is None:
        return
    h, w = frame.shape[:2]
    panel_h = 140
    y_start = h - panel_h

    # Background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_start), (w, h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Title
    cv2.putText(frame, "DEMO-BLUR: Naive OCR vs Sharpness+Voting",
                (10, y_start + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # Left side: worst (blurriest) crop
    worst_crop = comparison.get('worst_crop')
    if worst_crop is not None:
        crop_h = 80
        aspect = worst_crop.shape[1] / max(worst_crop.shape[0], 1)
        crop_w = int(crop_h * aspect)
        crop_w = min(crop_w, 200)
        try:
            resized = cv2.resize(worst_crop, (crop_w, crop_h))
            frame[y_start + 30:y_start + 30 + crop_h, 10:10 + crop_w] = resized
        except Exception:
            pass
        cv2.putText(frame, "WORST (blurry)", (10, y_start + 30 + crop_h + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        worst_text = comparison.get('worst_ocr_text', '???')
        worst_conf = comparison.get('worst_ocr_conf', 0)
        cv2.putText(frame, f'OCR: "{worst_text}" ({worst_conf:.2f})',
                    (10 + crop_w + 10, y_start + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        cv2.putText(frame, f'Sharp: {comparison.get("worst_score", 0):.1f}',
                    (10 + crop_w + 10, y_start + 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

    # Right side: voted result from best crops
    mid = w // 2
    best_crops = comparison.get('best_crops', [])
    for j, crop in enumerate(best_crops[:3]):
        crop_h = 60
        aspect = crop.shape[1] / max(crop.shape[0], 1)
        crop_w = int(crop_h * aspect)
        crop_w = min(crop_w, 120)
        x_pos = mid + j * (crop_w + 8)
        try:
            resized = cv2.resize(crop, (crop_w, crop_h))
            frame[y_start + 30:y_start + 30 + crop_h, x_pos:x_pos + crop_w] = resized
        except Exception:
            pass

    cv2.putText(frame, "BEST (sharp, voted)", (mid, y_start + 30 + 60 + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    voted_text = comparison.get('voted_text', '???')
    voted_conf = comparison.get('voted_conf', 0)
    cv2.putText(frame, f'VOTED: "{voted_text}" ({voted_conf:.2f})',
                (mid, y_start + 30 + 60 + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


def draw_fps(frame: np.ndarray, fps: float):
    """Draw FPS counter in the top-left."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


# ══════════════════════════════════════════════════════════════════════
#  PRINT SAMPLE PLATES (utility)
# ══════════════════════════════════════════════════════════════════════
def print_sample_plates(n: int = 20):
    """Print n random plates from the database for making physical props."""
    import sqlite3
    db_path = get_db_path()
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        '''SELECT v.license_plate, v.vehicle_description, o.full_name, f.account_balance
           FROM vehicles v
           JOIN owners o ON v.owner_id = o.owner_id
           JOIN financials f ON o.mock_pan = f.mock_pan
           ORDER BY RANDOM() LIMIT ?''', (n,)
    ).fetchall()
    conn.close()

    print("\n" + "=" * 70)
    print("  SAMPLE PLATES — Print these for demo props")
    print("=" * 70)
    for r in rows:
        print(f"  {r['license_plate']:16s}  {r['vehicle_description']:30s}  "
              f"{r['full_name']:25s}  Rs.{r['account_balance']:>8,}")
    print("=" * 70 + "\n")


# ══════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(description="VisionTraffic — Live CV Pipeline")
    parser.add_argument("--replay", type=str, default=None,
                        help="Path to a pre-recorded video file (instead of webcam)")
    parser.add_argument("--demo-blur", action="store_true",
                        help="Enable demo-blur comparison panel")
    parser.add_argument("--no-gpu", action="store_true",
                        help="Force CPU inference (no CUDA)")
    parser.add_argument("--camera-id", type=str, default="CAM_1",
                        help="Camera identifier for idempotency keys")
    parser.add_argument("--print-plates", action="store_true",
                        help="Print sample plates from DB and exit")
    parser.add_argument("--device", type=int, default=0,
                        help="Webcam device index (default: 0)")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Print plates and exit ──────────────────────────────────────
    if args.print_plates:
        print_sample_plates()
        return

    # ── Load configuration ─────────────────────────────────────────
    cfg = load_config()
    cfg.camera_id = args.camera_id
    if args.replay:
        cfg.replay_file = args.replay
    cfg.video_device = args.device

    # ── COCO class names ───────────────────────────────────────────
    class_names = {
        0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
        5: "bus", 7: "truck", 9: "traffic_light"
    }

    # ── Initialize models ──────────────────────────────────────────
    print("[pipeline] Loading YOLO model...")
    model_path = os.path.join(get_parent_dir(), YOLO_MODEL_PATH)
    if not os.path.exists(model_path):
        model_path = YOLO_MODEL_PATH  # fallback to local
    detector = YOLODetector(model_path=model_path, conf_threshold=YOLO_CONF_THRESHOLD)

    print("[pipeline] Initializing tracker...")
    tracker_obj = ObjectTracker()

    print("[pipeline] Initializing helmet classifier (heuristic)...")
    helmet_clf = HelmetClassifier()

    print("[pipeline] Initializing plate localiser (contour heuristic)...")
    plate_loc = PlateLocaliser()

    print("[pipeline] Initializing OCR engine...")
    use_gpu = not args.no_gpu
    ocr_engine = OCREngine(gpu=use_gpu)
    ocr_processor = PlateOCRProcessor(
        ocr_engine=ocr_engine,
        buffer_size=cfg.plate_buffer_size,
        top_k=cfg.sharpest_crops_to_ocr,
    )

    print("[pipeline] Initializing violation tracker...")
    viol_tracker = ViolationTracker()

    # ── Open video source ──────────────────────────────────────────
    if cfg.replay_file:
        print(f"[pipeline] Opening replay: {cfg.replay_file}")
        cap = cv2.VideoCapture(cfg.replay_file)
    else:
        print(f"[pipeline] Opening webcam device {cfg.video_device}")
        cap = cv2.VideoCapture(cfg.video_device)

    if not cap.isOpened():
        print("[ERROR] Cannot open video source!")
        return

    # ── Stop-line calibration ──────────────────────────────────────
    calibrator = StopLineCalibrator()
    if not cfg.stop_line.is_set:
        print("[pipeline] Stop line not set — calibrating...")
        ret, first_frame = cap.read()
        if ret:
            result = calibrator.calibrate(first_frame)
            if result:
                cfg.stop_line.x1, cfg.stop_line.y1 = result[0], result[1]
                cfg.stop_line.x2, cfg.stop_line.y2 = result[2], result[3]
                save_config(cfg)
                print(f"[pipeline] Stop line set: ({cfg.stop_line.x1},{cfg.stop_line.y1}) → "
                      f"({cfg.stop_line.x2},{cfg.stop_line.y2})")
            else:
                print("[pipeline] Calibration cancelled — continuing without stop line")

    # ── State ──────────────────────────────────────────────────────
    signal_state = "GREEN"
    prev_signal_state = "GREEN"
    frame_count = 0
    show_demo_blur = args.demo_blur
    last_demo_comparison = None

    # Per-track plate read cache (to display plate info before violation)
    plate_read_cache: dict[int, tuple[str, float, dict | None]] = {}  # track_id -> (plate, conf, info)

    # FPS tracking
    fps = 0.0
    fps_start_time = time.time()
    fps_frame_count = 0

    print("\n[pipeline] ═══════════════════════════════════════════")
    print("[pipeline]  VisionTraffic — LIVE FEED ACTIVE")
    print("[pipeline]  Controls: r=RED  g=GREEN  c=calibrate  d=demo-blur  q=quit")
    print("[pipeline] ═══════════════════════════════════════════\n")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            if cfg.replay_file:
                # Loop replay
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            print("[pipeline] Frame read failed — exiting")
            break

        frame_count += 1
        display_frame = frame.copy()

        # ── 1. YOLO detection ─────────────────────────────────────
        detections = detector.detect(frame)

        # ── 2. ByteTrack tracking ─────────────────────────────────
        detections = tracker_obj.update(detections)

        # ── 3. Split detections ───────────────────────────────────
        vehicle_dets = filter_by_class(detections, VEHICLE_CLASSES)
        person_dets = filter_by_class(detections, {PERSON_CLASS})
        two_wheeler_dets = filter_by_class(detections, TWO_WHEELER_CLASSES)

        # ── 4. Draw bounding boxes ────────────────────────────────
        draw_bboxes_and_labels(display_frame, detections, class_names)

        # ── 5. Per-vehicle violation checks ───────────────────────
        if vehicle_dets.xyxy is not None and len(vehicle_dets.xyxy) > 0:
            centroids = get_centroids(vehicle_dets)

            for i in range(len(vehicle_dets.xyxy)):
                bbox = vehicle_dets.xyxy[i]
                cls_id = int(vehicle_dets.class_id[i]) if vehicle_dets.class_id is not None else -1
                track_id = int(vehicle_dets.tracker_id[i]) if vehicle_dets.tracker_id is not None else -1
                cx, cy = centroids[i]

                if track_id < 0:
                    continue

                violation_info = None

                # ── 5a. Red-light check ───────────────────────────
                if cfg.stop_line.is_set:
                    rl = check_red_light(
                        track_id, (cx, cy), cfg.stop_line,
                        signal_state, viol_tracker
                    )
                    if rl is not None:
                        violation_info = rl
                        print(f"[VIOLATION] RED LIGHT — track #{track_id} crossed stop line!")

                # ── 5b. Helmet check (two-wheelers only) ──────────
                if cls_id in TWO_WHEELER_CLASSES:
                    rider_idx = find_rider_for_vehicle(person_dets, bbox)
                    if rider_idx is not None:
                        rider_bbox = person_dets.xyxy[rider_idx]
                        head_crop = crop_head_region(frame, rider_bbox, HELMET_HEAD_RATIO)
                        nh = check_no_helmet(track_id, head_crop, helmet_clf, viol_tracker)
                        if nh is not None:
                            violation_info = nh
                            print(f"[VIOLATION] NO HELMET — track #{track_id}")

                # ── 6. On violation → plate OCR pipeline ──────────
                if violation_info is not None:
                    x1, y1, x2, y2 = bbox.astype(int)
                    # Clamp to frame bounds
                    fh, fw = frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(fw, x2), min(fh, y2)
                    vehicle_crop = frame[y1:y2, x1:x2]

                    if vehicle_crop.size > 0:
                        # Localize plate within vehicle crop
                        plate_rect = plate_loc.localise(vehicle_crop)
                        if plate_rect is not None:
                            px, py, pw, ph = plate_rect
                            plate_crop = vehicle_crop[py:py+ph, px:px+pw]

                            if plate_crop.size > 0:
                                # Demo-blur: optionally corrupt some crops
                                if show_demo_blur and frame_count % 3 != 0:
                                    plate_crop_to_buffer = apply_demo_blur(plate_crop)
                                else:
                                    plate_crop_to_buffer = plate_crop

                                ocr_processor.add_crop(track_id, plate_crop_to_buffer)

                                # Process when buffer is ready
                                if ocr_processor.is_ready(track_id):
                                    # Check if already processed for this violation type
                                    vtype = violation_info['violation_type']
                                    okey = (track_id, vtype)
                                    if okey not in viol_tracker.ocr_processed:
                                        viol_tracker.ocr_processed.add(okey)

                                        plate_text, confidence = ocr_processor.process(track_id)
                                        print(f"[OCR] Track #{track_id}: '{plate_text}' (conf: {confidence:.3f})")

                                        if plate_text:
                                            # Lookup for display
                                            info = lookup_plate_info(plate_text)
                                            plate_read_cache[track_id] = (plate_text, confidence, info)

                                            # Process violation
                                            fine = get_fine_amount(vtype, cfg.fine_schedule)
                                            ikey = build_idempotency_key(
                                                cfg.camera_id, track_id, vtype, frame_count
                                            )
                                            result = handle_violation(
                                                plate_text, confidence, vtype, fine, ikey,
                                                cfg.confidence_threshold, viol_tracker,
                                                frame_count, TOAST_DURATION_FRAMES
                                            )
                                            if result and result.get('success'):
                                                print(f"[FINE] {result.get('message', '')}")

                                        # Get demo-blur comparison data
                                        if show_demo_blur:
                                            last_demo_comparison = ocr_processor.get_demo_blur_comparison(track_id)

                # Always buffer plate crops for all tracked vehicles
                # (even without violation, so we have data ready)
                elif track_id not in viol_tracker.ocr_processed:
                    x1v, y1v, x2v, y2v = bbox.astype(int)
                    fh, fw = frame.shape[:2]
                    x1v, y1v = max(0, x1v), max(0, y1v)
                    x2v, y2v = min(fw, x2v), min(fh, y2v)
                    vehicle_crop = frame[y1v:y2v, x1v:x2v]
                    if vehicle_crop.size > 0:
                        plate_rect = plate_loc.localise(vehicle_crop)
                        if plate_rect is not None:
                            px, py, pw, ph = plate_rect
                            plate_crop = vehicle_crop[py:py+ph, px:px+pw]
                            if plate_crop.size > 0:
                                ocr_processor.add_crop(track_id, plate_crop)

                # ── 7. Draw plate info near bbox ──────────────────
                if track_id in plate_read_cache:
                    ptext, pconf, pinfo = plate_read_cache[track_id]
                    bx1 = int(bbox[0])
                    by2 = int(bbox[3]) + 15
                    draw_plate_info(display_frame, ptext, pinfo, bx1, by2)

                # ── Update centroid for next frame ────────────────
                viol_tracker.update_centroid(track_id, (cx, cy))

        # ── 8. Draw overlays ──────────────────────────────────────
        draw_signal_indicator(display_frame, signal_state, frame_count)
        draw_stop_line(display_frame, cfg.stop_line, signal_state)
        draw_violation_toast(display_frame, viol_tracker.get_active_toasts(frame_count), frame_count)
        draw_needs_review(display_frame, viol_tracker.needs_review)

        if show_demo_blur:
            draw_demo_blur_panel(display_frame, last_demo_comparison)

        # ── 9. FPS ────────────────────────────────────────────────
        fps_frame_count += 1
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            fps = fps_frame_count / elapsed
            fps_frame_count = 0
            fps_start_time = time.time()
        draw_fps(display_frame, fps)

        # ── 10. Display ───────────────────────────────────────────
        cv2.imshow(WINDOW_NAME, display_frame)

        # ── 11. Keyboard input ────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[pipeline] Quitting...")
            break
        elif key == ord('r'):
            if signal_state != "RED":
                signal_state = "RED"
                print("[signal] → RED")
        elif key == ord('g'):
            if signal_state != "GREEN":
                prev_signal_state = signal_state
                signal_state = "GREEN"
                viol_tracker.on_signal_change_to_green()
                print("[signal] → GREEN")
        elif key == ord('c'):
            ret, cal_frame = cap.read()
            if ret:
                result = calibrator.calibrate(cal_frame)
                if result:
                    cfg.stop_line.x1, cfg.stop_line.y1 = result[0], result[1]
                    cfg.stop_line.x2, cfg.stop_line.y2 = result[2], result[3]
                    save_config(cfg)
                    print(f"[pipeline] Stop line recalibrated: "
                          f"({cfg.stop_line.x1},{cfg.stop_line.y1}) → "
                          f"({cfg.stop_line.x2},{cfg.stop_line.y2})")
        elif key == ord('d'):
            show_demo_blur = not show_demo_blur
            print(f"[pipeline] Demo-blur panel: {'ON' if show_demo_blur else 'OFF'}")

    # ── Cleanup ────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print("[pipeline] Done.")


if __name__ == "__main__":
    main()
