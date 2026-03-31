import cv2
import numpy as np

from currency_config import CLASS_VALUES


def fmt_amount(amount: float) -> str:
    return f"₹{amount:.2f}"


def draw_bounding_boxes(frame, boxes_data, detection_states):
    for xyxy, cls, conf in boxes_data:
        x1, y1, x2, y2 = map(int, xyxy)
        is_confirmed = detection_states.get(cls, {}).get("confirmed", False)
        color = (0, 220, 80) if is_confirmed else (0, 200, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{cls}  {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_stability_bars(frame, detection_states):
    bar_y = frame.shape[0] - 40
    for i, cls in enumerate(sorted(detection_states)):
        info = detection_states[cls]
        progress = info["progress"]
        confirmed = info["confirmed"]
        bx, bw, bh = 10, 180, 10
        by = bar_y - i * (bh + 6)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (50, 50, 70), -1)
        fill_color = (0, 220, 120) if confirmed else (0, 170, 255)
        cv2.rectangle(frame, (bx, by), (bx + int(bw * progress), by + bh), fill_color, -1)
        status = "✓" if confirmed else f"{int(progress * 100)}%"
        label = f"{cls.replace('_', ' ')} {status}"
        cv2.putText(frame, label, (bx + bw + 8, by + bh - 1),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
    return frame


def draw_hud_panel(frame, totals, total_amount):
    h, w = frame.shape[:2]
    panel_w = 260
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w, 0), (w, h), (18, 18, 28), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    x0, y = w - panel_w + 12, 30
    cv2.putText(frame, "CURRENCY DETECTOR", (x0, y),
        cv2.FONT_HERSHEY_DUPLEX, 0.52, (120, 220, 255), 1, cv2.LINE_AA)
    y += 28
    cv2.line(frame, (x0, y), (w - 12, y), (60, 60, 90), 1)
    y += 18
    cv2.putText(frame, "DETECTED", (x0, y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 200), 1)
    y += 20
    if totals:
        for cls, count in sorted(totals.items()):
            val = CLASS_VALUES.get(cls, 0)
            label = f"  {cls.replace('_', ' ')} x{count}"
            cv2.putText(frame, label, (x0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 240, 200), 1, cv2.LINE_AA)
            y += 20
            sub = f"    = {fmt_amount(val * count)}"
            cv2.putText(frame, sub, (x0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 200, 140), 1, cv2.LINE_AA)
            y += 18
    else:
        cv2.putText(frame, "  (none yet)", (x0, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, (100, 100, 130), 1)
        y += 22
    y += 6
    cv2.line(frame, (x0, y), (w - 12, y), (60, 60, 90), 1)
    y += 22
    total_str = fmt_amount(total_amount)
    cv2.putText(frame, "TOTAL", (x0, y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 160, 200), 1)
    y += 26
    cv2.putText(frame, total_str, (x0, y),
        cv2.FONT_HERSHEY_DUPLEX, 0.90, (80, 255, 180), 2, cv2.LINE_AA)
    return frame
