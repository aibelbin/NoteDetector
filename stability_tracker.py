import threading
import time
from collections import defaultdict

from currency_config import CLASS_VALUES, STABILITY_DURATION


class StabilityTracker:
    """
    Thread-safe tracker for detection stability.

    A class is "confirmed" only after STABILITY_DURATION seconds of
    uninterrupted detection above the confidence threshold. Shared between
    the WebRTC video processor thread and the Streamlit main thread.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.first_seen: dict[str, float] = {}
        self.confirmed: dict[str, bool] = {}

        # Tallies (managed under the same lock)
        self.total_amount: float = 0.0
        self.detection_counts: dict[str, int] = defaultdict(int)

        # TTS message queue consumed by the main thread
        self._pending_tts: list[str] = []

        # Debounce for total announcement
        self._last_confirm_time: float = 0.0
        self._total_announced_at: float = 0.0

    def update(self, detected_classes: set[str]) -> None:
        """Called every frame from the video processor thread."""
        with self._lock:
            now = time.time()

            # Remove classes that disappeared
            gone = set(self.first_seen) - detected_classes
            for cls in gone:
                self.first_seen.pop(cls, None)
                self.confirmed.pop(cls, None)

            # Check each currently detected class
            for cls in detected_classes:
                if cls not in self.first_seen:
                    self.first_seen[cls] = now
                    self.confirmed[cls] = False

                elapsed = now - self.first_seen[cls]
                if elapsed >= STABILITY_DURATION and not self.confirmed.get(cls, False):
                    self.confirmed[cls] = True
                    value = CLASS_VALUES.get(cls, 0)
                    self.total_amount += value
                    self.detection_counts[cls] += 1
                    self._last_confirm_time = now

                    spoken = cls.replace("_", " ")
                    self._pending_tts.append(f"Detected {spoken}, {value} rupees")

            # Announce total after a quiet pause (2 seconds)
            if (
                self.total_amount > 0
                and self._last_confirm_time > self._total_announced_at
                and (now - self._last_confirm_time) >= 2.0
            ):
                self._total_announced_at = now
                self._pending_tts.append(
                    f"Total now is {self.total_amount:.0f} rupees"
                )

    def get_draw_state(self) -> dict:
        """
        Called from the video processor thread to get state for drawing.
        Does NOT consume the TTS queue.
        """
        with self._lock:
            now = time.time()
            detections = {}
            for cls in self.first_seen:
                elapsed = now - self.first_seen[cls]
                progress = min(1.0, elapsed / STABILITY_DURATION)
                detections[cls] = {
                    "confirmed": self.confirmed.get(cls, False),
                    "progress": progress,
                }
            return {
                "detections": detections,
                "totals": dict(self.detection_counts),
                "total_amount": self.total_amount,
            }

    def get_snapshot(self) -> dict:
        """
        Called from the Streamlit main thread.
        Returns current state AND consumes pending TTS messages.
        """
        with self._lock:
            now = time.time()
            detections = {}
            for cls in self.first_seen:
                elapsed = now - self.first_seen[cls]
                progress = min(1.0, elapsed / STABILITY_DURATION)
                detections[cls] = {
                    "confirmed": self.confirmed.get(cls, False),
                    "progress": progress,
                }

            tts = list(self._pending_tts)
            self._pending_tts.clear()

            return {
                "detections": detections,
                "totals": dict(self.detection_counts),
                "total_amount": self.total_amount,
                "tts_messages": tts,
            }

    def reset(self):
        """Clear all state."""
        with self._lock:
            self.first_seen.clear()
            self.confirmed.clear()
            self.total_amount = 0.0
            self.detection_counts.clear()
            self._last_confirm_time = 0.0
            self._total_announced_at = 0.0
            self._pending_tts.append("Totals reset")
