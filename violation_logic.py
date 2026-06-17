"""
VisionTraffic_an — Violation Detection Logic
==============================================
Stop-line crossing (red-light), helmet-absence check, fine lookup,
idempotency key generation, and database integration via the parent
project's ``db_helpers`` module.
"""

from __future__ import annotations

import sys
import os

# ── Import backend helpers from parent directory ──────────────────────
_PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from db_helpers import lookup_by_plate, process_violation, get_violation_history  # noqa: E402


# ══════════════════════════════════════════════════════════════════════
#  GEOMETRY — line-side test for stop-line crossing
# ══════════════════════════════════════════════════════════════════════
def _line_side(px: float, py: float,
               x1: float, y1: float,
               x2: float, y2: float) -> float:
    """
    Cross-product signed distance from point ``(px, py)`` to the
    directed line ``(x1, y1) → (x2, y2)``.

    Returns
    -------
    Positive → left of the line, negative → right, zero → on the line.
    """
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def crossed_stop_line(
    centroid: tuple[float, float],
    prev_centroid: tuple[float, float] | None,
    stop_line,
) -> bool:
    """
    Return True if the centroid crossed the stop line between the
    previous and current frame.

    Parameters
    ----------
    stop_line : object with ``x1, y1, x2, y2`` attributes.
    """
    if prev_centroid is None:
        return False
    cx, cy = centroid
    px, py = prev_centroid
    side_now  = _line_side(cx, cy, stop_line.x1, stop_line.y1,
                           stop_line.x2, stop_line.y2)
    side_prev = _line_side(px, py, stop_line.x1, stop_line.y1,
                           stop_line.x2, stop_line.y2)
    # Sign change ⇒ crossing
    return side_now * side_prev < 0


# ══════════════════════════════════════════════════════════════════════
#  VIOLATION TRACKER  (per-track state management)
# ══════════════════════════════════════════════════════════════════════
class ViolationTracker:
    """Central bookkeeper for per-track violation state, toasts, and
    the needs-review list."""

    def __init__(self):
        self.prev_centroids: dict[int, tuple[float, float]] = {}
        self.red_light_fired: set[int] = set()
        self.helmet_fired:    set[int] = set()
        self.ocr_processed:   set[tuple[int, str]] = set()
        self.needs_review:    list[dict] = []
        self.active_toasts:   list[dict] = []

    # ── centroid tracking ─────────────────────────────────────────
    def update_centroid(self, track_id: int, centroid: tuple[float, float]):
        self.prev_centroids[track_id] = centroid

    def get_prev_centroid(self, track_id: int) -> tuple[float, float] | None:
        return self.prev_centroids.get(track_id)

    # ── signal phase transitions ──────────────────────────────────
    def on_signal_change_to_green(self):
        """Reset red-light fired set when signal turns GREEN."""
        self.red_light_fired.clear()

    # ── toast management ──────────────────────────────────────────
    def add_toast(self, toast: dict):
        self.active_toasts.append(toast)

    def get_active_toasts(self, current_frame: int) -> list[dict]:
        """Return non-expired toasts and prune expired ones."""
        self.active_toasts = [
            t for t in self.active_toasts
            if current_frame - t["frame_created"] < t["duration"]
        ]
        return self.active_toasts

    # ── needs-review list ─────────────────────────────────────────
    def add_needs_review(self, item: dict):
        self.needs_review.append(item)
        if len(self.needs_review) > 10:
            self.needs_review = self.needs_review[-10:]


# ══════════════════════════════════════════════════════════════════════
#  VIOLATION CHECKS
# ══════════════════════════════════════════════════════════════════════
def check_red_light(
    track_id: int,
    centroid: tuple[float, float],
    stop_line,
    signal_state: str,
    tracker: ViolationTracker,
) -> dict | None:
    """
    Check whether *track_id* just crossed the stop line while the
    signal is RED.  Returns a violation info dict or None.

    Side effects: updates the centroid in *tracker* and marks the track
    as fired if a violation is detected.
    """
    prev = tracker.get_prev_centroid(track_id)

    if signal_state != "RED":
        # Still update centroid so we don't miss a crossing later
        tracker.update_centroid(track_id, centroid)
        return None

    if track_id in tracker.red_light_fired:
        tracker.update_centroid(track_id, centroid)
        return None

    if crossed_stop_line(centroid, prev, stop_line):
        tracker.red_light_fired.add(track_id)
        tracker.update_centroid(track_id, centroid)
        return {"violation_type": "red_light", "track_id": track_id}

    tracker.update_centroid(track_id, centroid)
    return None


def check_no_helmet(
    track_id: int,
    rider_head_crop,
    helmet_classifier,
    tracker: ViolationTracker,
) -> dict | None:
    """
    Run the helmet heuristic on a rider's head crop.  Returns a
    violation info dict or None.

    Parameters
    ----------
    helmet_classifier : object with ``.classify(crop) -> bool``
        Returns True if a helmet IS detected.
    """
    if track_id in tracker.helmet_fired:
        return None
    if rider_head_crop is None:
        return None

    has_helmet = helmet_classifier.classify(rider_head_crop)
    if not has_helmet:
        tracker.helmet_fired.add(track_id)
        return {"violation_type": "no_helmet", "track_id": track_id}
    return None


# ══════════════════════════════════════════════════════════════════════
#  FINE LOOKUP & IDEMPOTENCY
# ══════════════════════════════════════════════════════════════════════
def get_fine_amount(violation_type: str, fine_schedule: dict) -> int:
    """Look up the fine amount for *violation_type* from the schedule."""
    return fine_schedule.get(violation_type, 1000)


def build_idempotency_key(
    camera_id: str,
    track_id: int,
    violation_type: str,
    frame_number: int,
) -> str:
    """Build a deterministic key that prevents double-deductions."""
    return f"{camera_id}_{track_id}_{violation_type}_{frame_number}"


# ══════════════════════════════════════════════════════════════════════
#  VIOLATION HANDLER (DB integration)
# ══════════════════════════════════════════════════════════════════════
def handle_violation(
    plate: str,
    confidence: float,
    violation_type: str,
    fine_amount: int,
    idempotency_key: str,
    confidence_threshold: float,
    tracker: ViolationTracker,
    frame_number: int,
    toast_duration: int = 90,
) -> dict | None:
    """
    If OCR confidence ≥ threshold → call ``process_violation()`` in the
    DB and display a toast.
    If confidence is below threshold → add to the needs-review list
    instead (a misread plate must never silently deduct the wrong
    person's balance).

    Returns the ``process_violation`` result dict, or None.
    """
    if confidence >= confidence_threshold:
        result = process_violation(plate, violation_type, fine_amount, idempotency_key)

        toast = {
            "type":          violation_type,
            "plate":         plate,
            "owner_name":    result.get("owner_name", "Unknown"),
            "fine":          fine_amount,
            "balance":       result.get("new_balance", 0),
            "frame_created": frame_number,
            "duration":      toast_duration,
            "success":       result.get("success", False),
            "message":       result.get("message", ""),
        }
        tracker.add_toast(toast)
        return result

    else:
        # Below confidence threshold — do NOT auto-fine
        info = lookup_by_plate(plate)
        review_item = {
            "plate":          plate,
            "confidence":     confidence,
            "violation_type": violation_type,
            "frame_number":   frame_number,
            "owner_info":     info,
        }
        tracker.add_needs_review(review_item)
        return None


# ══════════════════════════════════════════════════════════════════════
#  PLATE INFO LOOKUP  (display-only)
# ══════════════════════════════════════════════════════════════════════
def lookup_plate_info(plate: str) -> dict | None:
    """Convenience wrapper around ``db_helpers.lookup_by_plate()``."""
    return lookup_by_plate(plate)
