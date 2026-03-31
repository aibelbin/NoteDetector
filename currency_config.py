# ─── Currency Configuration ────────────────────────────────────────────────────
# Maps YOLO model class names (case-sensitive) to their rupee values.
# Update these to match your trained model's class names.

CLASS_VALUES = {
    # Coins
    "coin_1": 1,
    "coin_2": 2,
    "coin_5": 5,
    "coin_10": 10,
    "coin_20": 20,
    # Notes
    "note_10": 10,
    "note_20": 20,
    "note_50": 50,
    "note_100": 100,
    "note_200": 200,
    "note_500": 500,
    "note_2000": 2000,
}

# Detection settings
CONFIDENCE_THRESHOLD = 0.55
STABILITY_DURATION = 1.5  # seconds a detection must be stable before counting
IOU_THRESHOLD = 0.45

# Default model path (relative to detector/ directory)
DEFAULT_MODEL_PATH = "models/best.pt"
