"""
VisionTraffic_an — Object Detection, Tracking & Heuristic Classifiers
=======================================================================
Wraps Ultralytics YOLO11n for detection, supervision ByteTrack for
multi-object tracking, and provides heuristic classifiers for helmet
detection and license-plate localisation.

Heuristic components are clearly marked as PLACEHOLDERS — a production
system would replace them with fine-tuned classifiers / detectors.
"""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from config import (
    PLATE_ASPECT_RATIO_RANGE,
    PLATE_AREA_RANGE,
)


# ══════════════════════════════════════════════════════════════════════
#  YOLO DETECTOR
# ══════════════════════════════════════════════════════════════════════
class YOLODetector:
    """Thin wrapper around Ultralytics YOLO for single-frame inference."""

    def __init__(self, model_path: str = "yolo11n.pt", conf_threshold: float = 0.35):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf = conf_threshold
        print(f"[YOLODetector] Loaded {model_path} (conf={conf_threshold})")

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Run inference and return supervision Detections."""
        results = self.model(frame, conf=self.conf, verbose=False)[0]
        return sv.Detections.from_ultralytics(results)


# ══════════════════════════════════════════════════════════════════════
#  BYTETRACK TRACKER
# ══════════════════════════════════════════════════════════════════════
class ObjectTracker:
    """Wraps supervision's ByteTrack for persistent object IDs across frames."""

    def __init__(self):
        self.tracker = sv.ByteTrack(
            track_activation_threshold=0.25,
            lost_track_buffer=30,          # keep ghost tracks for 30 frames
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )
        print("[ObjectTracker] ByteTrack initialised")

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Assign / update track IDs on the incoming detections."""
        return self.tracker.update_with_detections(detections)

    def reset(self):
        """Clear all tracks (e.g. on video restart)."""
        self.tracker.reset()


# ══════════════════════════════════════════════════════════════════════
#  HELMET CLASSIFIER — HEURISTIC PLACEHOLDER
# ══════════════════════════════════════════════════════════════════════
class HelmetClassifier:
    """
    ⚠️  PLACEHOLDER HEURISTIC — NOT a trained model.

    Analyses the head-region crop of a motorcycle rider and guesses
    whether a helmet is present based on colour distribution in HSV
    space.  Deliberately *conservative*: it prefers to report "helmet
    present" (True) so that no-helmet violations only fire when there
    is a strong visual signal.

    A production system would swap this for a fine-tuned binary
    classifier (MobileNet / ResNet on a helmet dataset).
    """

    # HSV ranges that commonly correspond to helmets
    _HELMET_RANGES = [
        # Dark / black helmets
        {"lower": (0, 0, 0),      "upper": (180, 100, 80)},
        # White helmets
        {"lower": (0, 0, 200),    "upper": (180, 30, 255)},
        # Safety orange / yellow
        {"lower": (10, 100, 150), "upper": (35, 255, 255)},
        # Red (wraps around hue 0)
        {"lower": (0, 100, 100),  "upper": (10, 255, 255)},
        {"lower": (170, 100, 100), "upper": (180, 255, 255)},
        # Blue
        {"lower": (100, 100, 100), "upper": (130, 255, 255)},
    ]

    _MIN_PIXEL_RATIO = 0.20      # ≥ 20 % of pixels in helmet colours → helmet

    def classify(self, head_crop: np.ndarray) -> bool:
        """
        Returns
        -------
        True  — helmet IS detected (wearing helmet)
        False — no helmet detected
        """
        if head_crop is None:
            return True                     # no crop → assume safe
        h, w = head_crop.shape[:2]
        if h < 15 or w < 15:
            return True                     # too small to judge

        hsv = cv2.cvtColor(head_crop, cv2.COLOR_BGR2HSV)
        combined_mask = np.zeros((h, w), dtype=np.uint8)

        for r in self._HELMET_RANGES:
            lo = np.array(r["lower"], dtype=np.uint8)
            hi = np.array(r["upper"], dtype=np.uint8)
            mask = cv2.inRange(hsv, lo, hi)
            combined_mask = cv2.bitwise_or(combined_mask, mask)

        ratio = np.count_nonzero(combined_mask) / (h * w)
        return ratio >= self._MIN_PIXEL_RATIO


# ══════════════════════════════════════════════════════════════════════
#  PLATE LOCALISER — CONTOUR HEURISTIC PLACEHOLDER
# ══════════════════════════════════════════════════════════════════════
class PlateLocaliser:
    """
    ⚠️  PLACEHOLDER HEURISTIC — NOT a trained plate detector.

    Uses adaptive thresholding + contour analysis to locate rectangular
    regions with plate-like aspect ratio and area inside a vehicle crop.

    A production system would use a fine-tuned YOLO model trained on a
    plate dataset (e.g. CCPD or OpenALPR).
    """

    def __init__(self):
        self.ar_min, self.ar_max = PLATE_ASPECT_RATIO_RANGE
        self.area_frac_min, self.area_frac_max = PLATE_AREA_RANGE

    def localise(self, vehicle_crop: np.ndarray) -> tuple[int, int, int, int] | None:
        """
        Attempt to find a license-plate region within *vehicle_crop*.

        Returns
        -------
        (x, y, w, h) relative to vehicle_crop, or None.
        If no contour qualifies, returns a fallback region (lower-third
        of the crop where plates typically sit).
        """
        crop_h, crop_w = vehicle_crop.shape[:2]
        if crop_h < 20 or crop_w < 20:
            return None

        crop_area = crop_h * crop_w

        # 1. Grayscale
        gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)

        # 2. Bilateral filter — reduce noise, keep edges
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)

        # 3. Adaptive threshold
        thresh = cv2.adaptiveThreshold(
            filtered, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=19, C=9,
        )

        # 4. Morphological close to merge characters into a blob
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        # 5. Find external contours
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates: list[tuple[int, int, int, int, int]] = []  # (x,y,w,h, area)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h == 0:
                continue
            aspect_ratio = w / h
            area = w * h
            area_frac = area / crop_area

            if (self.ar_min <= aspect_ratio <= self.ar_max
                    and self.area_frac_min <= area_frac <= self.area_frac_max
                    and w >= 20 and h >= 10):
                candidates.append((x, y, w, h, area))

        if candidates:
            # Return the largest qualifying candidate
            best = max(candidates, key=lambda c: c[4])
            return best[:4]

        # ── Fallback: lower-third of the vehicle crop ─────────────
        fallback_y = int(crop_h * 0.65)
        fallback_h = crop_h - fallback_y
        return (0, fallback_y, crop_w, fallback_h)


# ══════════════════════════════════════════════════════════════════════
#  UTILITY HELPERS
# ══════════════════════════════════════════════════════════════════════
def filter_by_class(detections: sv.Detections, class_ids: set) -> sv.Detections:
    """Return only detections whose class_id is in *class_ids*."""
    if detections.class_id is None or len(detections) == 0:
        return sv.Detections.empty()
    mask = np.array([int(c) in class_ids for c in detections.class_id])
    return detections[mask]


def get_centroids(detections: sv.Detections) -> np.ndarray:
    """Compute (cx, cy) centroids from xyxy boxes.  Returns shape (N, 2)."""
    if detections.xyxy is None or len(detections.xyxy) == 0:
        return np.empty((0, 2), dtype=np.float32)
    boxes = detections.xyxy
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return np.stack([cx, cy], axis=1)


def find_rider_for_vehicle(
    person_detections: sv.Detections,
    vehicle_bbox: np.ndarray,
) -> int | None:
    """
    Find the person detection that most likely corresponds to the rider
    of *vehicle_bbox*.

    Heuristic: the person whose bbox centre is closest to being inside
    (or near) the vehicle bbox wins, provided there is any overlap.

    Returns the index into *person_detections*, or None.
    """
    if person_detections.xyxy is None or len(person_detections) == 0:
        return None

    vx1, vy1, vx2, vy2 = vehicle_bbox
    # Expand vehicle bbox slightly for matching
    margin_x = (vx2 - vx1) * 0.15
    margin_y = (vy2 - vy1) * 0.3   # people sit above the bike
    ex1, ey1 = vx1 - margin_x, vy1 - margin_y
    ex2, ey2 = vx2 + margin_x, vy2 + margin_y

    best_idx = None
    best_dist = float("inf")

    for i in range(len(person_detections.xyxy)):
        px1, py1, px2, py2 = person_detections.xyxy[i]
        pcx = (px1 + px2) / 2
        pcy = (py1 + py2) / 2

        if ex1 <= pcx <= ex2 and ey1 <= pcy <= ey2:
            # Person centre is inside the expanded vehicle zone
            vcx = (vx1 + vx2) / 2
            vcy = (vy1 + vy2) / 2
            dist = ((pcx - vcx) ** 2 + (pcy - vcy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_idx = i

    return best_idx


def crop_head_region(
    frame: np.ndarray,
    person_bbox: np.ndarray,
    ratio: float = 0.25,
) -> np.ndarray | None:
    """
    Crop the top *ratio* of a person bounding box from *frame* (the
    approximate head region).

    Returns the crop, or None if the region is too small.
    """
    x1, y1, x2, y2 = person_bbox.astype(int)
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)

    box_h = y2 - y1
    head_h = max(int(box_h * ratio), 1)
    crop = frame[y1: y1 + head_h, x1: x2]
    if crop.size == 0:
        return None
    return crop
