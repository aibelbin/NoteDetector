import av
import numpy as np
from streamlit_webrtc import VideoProcessorBase
from ultralytics import YOLO

from currency_config import CLASS_VALUES, CONFIDENCE_THRESHOLD, IOU_THRESHOLD
from drawing import draw_bounding_boxes, draw_hud_panel, draw_stability_bars
from stability_tracker import StabilityTracker


class CoinDetectorProcessor(VideoProcessorBase):
    """WebRTC video processor that runs YOLO inference on each frame."""

    def __init__(self):
        self.model = None
        self.model_path = None
        self.tracker = StabilityTracker()

    def load_model(self, path: str):
        """Load or swap the YOLO model. Called from the Streamlit main thread."""
        if path and path != self.model_path:
            self.model = YOLO(path)
            self.model_path = path

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        if self.model is None:
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        h, w = img.shape[:2]
        panel_w = 260

        inference_region = img[:, : w - panel_w] if w > panel_w else img
        results = self.model(
            inference_region,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
        )

        detected_now: set[str] = set()
        boxes_data: list[tuple[np.ndarray, str, float]] = []

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < CONFIDENCE_THRESHOLD:
                    continue
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                if cls_name in CLASS_VALUES:
                    detected_now.add(cls_name)
                    boxes_data.append(
                        (box.xyxy[0].cpu().numpy(), cls_name, conf)
                    )

        self.tracker.update(detected_now)
        draw_state = self.tracker.get_draw_state()

        img = draw_bounding_boxes(img, boxes_data, draw_state["detections"])
        img = draw_stability_bars(img, draw_state["detections"])
        img = draw_hud_panel(img, draw_state["totals"], draw_state["total_amount"])

        return av.VideoFrame.from_ndarray(img, format="bgr24")
