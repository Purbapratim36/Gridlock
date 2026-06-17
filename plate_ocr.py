"""
VisionTraffic_an — Robust Plate OCR Pipeline  (Core Differentiator)
=====================================================================
Multi-frame sharpness-selected OCR with character-wise majority voting.

Instead of OCR-ing a single (possibly motion-blurred) frame, we:
  1. Buffer the last N plate crops per tracked object.
  2. Score each crop by **variance of the Laplacian** (sharpness metric).
  3. Select the **top-K sharpest** crops.
  4. Run EasyOCR on each.
  5. Apply **character-wise majority vote** — if 2-of-3 agree on a
     character, that character wins.

This approach is far more robust to motion blur than naive single-frame
OCR.  The ``--demo-blur`` flag adds a side-by-side visualisation
comparing worst-frame OCR vs. the voted result.
"""

from __future__ import annotations

import cv2
import numpy as np
from collections import Counter
from typing import Optional


# ══════════════════════════════════════════════════════════════════════
#  SHARPNESS SCORING
# ══════════════════════════════════════════════════════════════════════
def sharpness_score(image: np.ndarray) -> float:
    """
    Compute the variance of the Laplacian — a classic focus/sharpness
    metric.  Higher value → sharper image.
    """
    if image is None or image.size == 0:
        return 0.0
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return cv2.Laplacian(gray, cv2.CV_64F).var()


# ══════════════════════════════════════════════════════════════════════
#  PLATE CROP BUFFER  (per-track sliding window)
# ══════════════════════════════════════════════════════════════════════
class PlateCropBuffer:
    """Circular buffer storing the last *max_size* plate crops with their
    sharpness scores for a single tracked object."""

    def __init__(self, max_size: int = 10):
        self.max_size = max_size
        self.crops: list[np.ndarray] = []
        self.scores: list[float] = []

    # ── mutators ──────────────────────────────────────────────────
    def add(self, crop: np.ndarray) -> None:
        """Add a new crop; evict the oldest if the buffer is full."""
        score = sharpness_score(crop)
        if len(self.crops) >= self.max_size:
            self.crops.pop(0)
            self.scores.pop(0)
        self.crops.append(crop.copy())
        self.scores.append(score)

    def clear(self) -> None:
        self.crops.clear()
        self.scores.clear()

    # ── queries ───────────────────────────────────────────────────
    def get_sharpest(self, n: int = 3) -> list[tuple[np.ndarray, float]]:
        """Return the *n* sharpest crops as ``[(crop, score), …]``."""
        if not self.crops:
            return []
        paired = list(zip(self.crops, self.scores))
        paired.sort(key=lambda x: x[1], reverse=True)
        return paired[:n]

    def get_worst(self) -> tuple[np.ndarray, float] | None:
        """Return the single blurriest crop (for demo-blur comparison)."""
        if not self.crops:
            return None
        idx = min(range(len(self.scores)), key=lambda i: self.scores[i])
        return self.crops[idx], self.scores[idx]

    def is_ready(self) -> bool:
        """We need at least 3 crops for meaningful majority voting."""
        return len(self.crops) >= 3

    def __len__(self) -> int:
        return len(self.crops)


# ══════════════════════════════════════════════════════════════════════
#  OCR PRE-PROCESSING
# ══════════════════════════════════════════════════════════════════════
def preprocess_for_ocr(crop: np.ndarray) -> np.ndarray:
    """
    Prepare a plate crop for EasyOCR:
      1. Grayscale
      2. CLAHE contrast enhancement
      3. Bilateral filter (noise reduction, edge preservation)
      4. Resize so minimum height is 64 px (maintain aspect ratio)
    """
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop.copy()

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Bilateral filter
    filtered = cv2.bilateralFilter(enhanced, 9, 75, 75)

    # Resize to min height 64 px
    h, w = filtered.shape[:2]
    if h < 64 and h > 0:
        scale = 64.0 / h
        new_w = max(int(w * scale), 1)
        filtered = cv2.resize(filtered, (new_w, 64), interpolation=cv2.INTER_CUBIC)

    return filtered


# ══════════════════════════════════════════════════════════════════════
#  OCR ENGINE  (lazy-loaded EasyOCR wrapper)
# ══════════════════════════════════════════════════════════════════════
class OCREngine:
    """Lazy-loaded EasyOCR wrapper.  The reader is initialised on the
    first call to ``read_single`` (which downloads ~100 MB of models
    if not already cached)."""

    _ALLOWLIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ- "

    def __init__(self, gpu: bool = True):
        self._reader = None
        self._gpu = gpu

    def _ensure_loaded(self) -> None:
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(["en"], gpu=self._gpu)
            print("[OCREngine] EasyOCR loaded (gpu={})".format(self._gpu))

    def read_single(self, crop: np.ndarray) -> tuple[str, float]:
        """OCR a single plate crop.  Returns ``(text, confidence)``."""
        self._ensure_loaded()
        processed = preprocess_for_ocr(crop)
        try:
            results = self._reader.readtext(
                processed,
                allowlist=self._ALLOWLIST,
                paragraph=False,
                detail=1,
            )
        except Exception:
            return ("", 0.0)

        if not results:
            return ("", 0.0)

        texts: list[str] = []
        confs: list[float] = []
        for _bbox, text, conf in results:
            cleaned = text.upper().strip()
            cleaned = "".join(c for c in cleaned if c in self._ALLOWLIST)
            if cleaned:
                texts.append(cleaned)
                confs.append(conf)

        if not texts:
            return ("", 0.0)

        full_text = " ".join(texts)
        avg_conf = sum(confs) / len(confs)
        return (full_text, avg_conf)

    def read_batch(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """Run ``read_single`` on each crop."""
        return [self.read_single(c) for c in crops]


# ══════════════════════════════════════════════════════════════════════
#  CHARACTER-WISE MAJORITY VOTE
# ══════════════════════════════════════════════════════════════════════
def majority_vote(results: list[tuple[str, float]]) -> tuple[str, float]:
    """
    Given OCR results from the top-K sharpest crops, produce a single
    consensus plate string by **character-wise majority voting**.

    Algorithm
    ---------
    1. Filter out empty results.
    2. Pad all texts to the length of the longest.
    3. For each character position, take the most-common character.
       Ties are broken by the highest-confidence result.
    4. Confidence is scaled by agreement ratio:
       ``final_conf = mean(confs) × (0.5 + 0.5 × agreement_ratio)``
    """
    # 1. Filter empties
    valid = [(t, c) for t, c in results if t]
    if not valid:
        return ("", 0.0)
    if len(valid) == 1:
        return valid[0]

    texts = [t for t, _ in valid]
    confs = [c for _, c in valid]

    # 2. Pad to equal length
    max_len = max(len(t) for t in texts)
    padded = [t.ljust(max_len) for t in texts]

    # 3. Per-position majority vote
    voted_chars: list[str] = []
    agree_count = 0

    # Index of the highest-confidence result (for tie-breaking)
    best_idx = max(range(len(confs)), key=lambda i: confs[i])

    for pos in range(max_len):
        chars_at_pos = [p[pos] for p in padded]
        counter = Counter(chars_at_pos)
        most_common_char, most_common_count = counter.most_common(1)[0]

        # Check for ties
        top_count = most_common_count
        tied = [ch for ch, cnt in counter.items() if cnt == top_count]
        if len(tied) > 1:
            # Break tie using the highest-confidence result
            most_common_char = padded[best_idx][pos]

        voted_chars.append(most_common_char)

        # Track full agreement
        if most_common_count == len(padded):
            agree_count += 1

    voted_text = "".join(voted_chars).rstrip()

    # 4. Confidence with agreement scaling
    mean_conf = sum(confs) / len(confs)
    agreement_ratio = agree_count / max_len if max_len > 0 else 0.0
    final_conf = mean_conf * (0.5 + 0.5 * agreement_ratio)

    return (voted_text, final_conf)


# ══════════════════════════════════════════════════════════════════════
#  PLATE OCR PROCESSOR  (orchestrator)
# ══════════════════════════════════════════════════════════════════════
class PlateOCRProcessor:
    """Manages per-track plate crop buffers and runs the full
    buffer → sharpest → OCR → vote pipeline."""

    def __init__(
        self,
        ocr_engine: OCREngine,
        buffer_size: int = 10,
        top_k: int = 3,
    ):
        self.ocr = ocr_engine
        self.buffer_size = buffer_size
        self.top_k = top_k
        self.buffers: dict[int, PlateCropBuffer] = {}   # track_id → buffer

    # ── buffer management ─────────────────────────────────────────
    def add_crop(self, track_id: int, crop: np.ndarray) -> None:
        if track_id not in self.buffers:
            self.buffers[track_id] = PlateCropBuffer(self.buffer_size)
        self.buffers[track_id].add(crop)

    def is_ready(self, track_id: int) -> bool:
        return track_id in self.buffers and self.buffers[track_id].is_ready()

    # ── full pipeline ─────────────────────────────────────────────
    def process(self, track_id: int) -> tuple[str, float]:
        """Select sharpest → OCR → vote → return ``(plate, confidence)``."""
        if track_id not in self.buffers:
            return ("", 0.0)
        buf = self.buffers[track_id]
        sharpest = buf.get_sharpest(self.top_k)
        if not sharpest:
            return ("", 0.0)
        crops = [crop for crop, _score in sharpest]
        results = self.ocr.read_batch(crops)
        return majority_vote(results)

    # ── demo-blur comparison data ─────────────────────────────────
    def get_demo_blur_comparison(self, track_id: int) -> dict | None:
        """Build a dict with worst-vs-best comparison for the overlay."""
        if track_id not in self.buffers:
            return None
        buf = self.buffers[track_id]
        worst = buf.get_worst()
        sharpest = buf.get_sharpest(self.top_k)
        if not worst or not sharpest:
            return None

        worst_crop, worst_score = worst
        worst_ocr_text, worst_ocr_conf = self.ocr.read_single(worst_crop)

        best_crops = [c for c, _s in sharpest]
        best_scores = [s for _c, s in sharpest]
        best_results = self.ocr.read_batch(best_crops)
        voted_text, voted_conf = majority_vote(best_results)

        return {
            "worst_crop": worst_crop,
            "worst_score": worst_score,
            "worst_ocr_text": worst_ocr_text,
            "worst_ocr_conf": worst_ocr_conf,
            "best_crops": best_crops,
            "best_scores": best_scores,
            "voted_text": voted_text,
            "voted_conf": voted_conf,
        }

    # ── cleanup ───────────────────────────────────────────────────
    def clear_track(self, track_id: int) -> None:
        self.buffers.pop(track_id, None)

    def clear_all(self) -> None:
        self.buffers.clear()


# ══════════════════════════════════════════════════════════════════════
#  DEMO-BLUR HELPER
# ══════════════════════════════════════════════════════════════════════
def apply_demo_blur(crop: np.ndarray) -> np.ndarray:
    """Apply a synthetic horizontal motion-blur kernel to simulate
    camera shake / fast plate movement.  Used in ``--demo-blur`` mode."""
    kernel_size = 25
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(crop, -1, kernel)
