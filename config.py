"""
VisionTraffic_an — Configuration
==================================
Bridges the parent project's config module and adds CV-pipeline-specific
constants (COCO class IDs, model paths, thresholds, etc.).

The parent directory (one level up) contains:
  - config.py   → StopLine, Config, load_config(), save_config()
  - db_helpers.py
  - vision_traffic_mvp.db

We use importlib to import the parent's config.py explicitly by file
path, avoiding circular-import issues (since this file is also named
config.py).
"""

import sys
import os
import importlib.util

# ── Compute paths ─────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))

# ── Make parent dir importable for db_helpers, etc. ───────────────────
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

# ── Import parent config.py by file path (avoid circular import) ──────
_parent_config_path = os.path.join(_PARENT_DIR, "config.py")
_spec = importlib.util.spec_from_file_location("parent_config", _parent_config_path)
_parent_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_parent_config)

# ── Re-export parent config API ──────────────────────────────────────
StopLine    = _parent_config.StopLine
Config      = _parent_config.Config
load_config = _parent_config.load_config
save_config = _parent_config.save_config


# ══════════════════════════════════════════════════════════════════════
#  COCO CLASS MAPPINGS (YOLOv8 / YOLO11 pretrained on COCO)
# ══════════════════════════════════════════════════════════════════════
PERSON_CLASS     = 0
BICYCLE_CLASS    = 1
CAR_CLASS        = 2
MOTORCYCLE_CLASS = 3
BUS_CLASS        = 5
TRUCK_CLASS      = 7

VEHICLE_CLASSES     = {CAR_CLASS, MOTORCYCLE_CLASS, BUS_CLASS, TRUCK_CLASS}
TWO_WHEELER_CLASSES = {BICYCLE_CLASS, MOTORCYCLE_CLASS}


# ══════════════════════════════════════════════════════════════════════
#  MODEL & DETECTION SETTINGS
# ══════════════════════════════════════════════════════════════════════
YOLO_MODEL_PATH    = "yolo11n.pt"          # located in parent dir
YOLO_CONF_THRESHOLD = 0.35


# ══════════════════════════════════════════════════════════════════════
#  OCR SETTINGS
# ══════════════════════════════════════════════════════════════════════
OCR_ALLOWLIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ- "


# ══════════════════════════════════════════════════════════════════════
#  HELMET DETECTION
# ══════════════════════════════════════════════════════════════════════
HELMET_HEAD_RATIO = 0.25       # top 25% of person bbox = head region


# ══════════════════════════════════════════════════════════════════════
#  PLATE LOCALISATION (contour heuristic)
# ══════════════════════════════════════════════════════════════════════
PLATE_ASPECT_RATIO_RANGE = (2.0, 6.0)       # width / height
PLATE_AREA_RANGE         = (0.01, 0.40)      # fraction of vehicle crop


# ══════════════════════════════════════════════════════════════════════
#  DEMO-BLUR
# ══════════════════════════════════════════════════════════════════════
DEMO_BLUR_CORRUPTION_RATIO = 0.6            # fraction of crops to blur


# ══════════════════════════════════════════════════════════════════════
#  OVERLAY / DISPLAY
# ══════════════════════════════════════════════════════════════════════
TOAST_DURATION_FRAMES = 90                  # ~3 seconds at 30 fps


# ══════════════════════════════════════════════════════════════════════
#  PATH HELPERS
# ══════════════════════════════════════════════════════════════════════
def get_parent_dir() -> str:
    """Return the absolute path to the parent VisionTraffic project directory."""
    return _PARENT_DIR


def get_db_path() -> str:
    """Return the absolute path to the SQLite database file."""
    return os.path.join(_PARENT_DIR, "vision_traffic_mvp.db")
