import os
import time
import tempfile

import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

from currency_config import CLASS_VALUES, DEFAULT_MODEL_PATH
from video_processor import CoinDetectorProcessor
from tts import speak_in_browser

st.set_page_config(
    page_title="Coin & Currency Detector",
    page_icon="\U0001fa99",
    layout="wide",
)

st.title("\U0001fa99 Coin & Currency Detector")
st.caption(
    "Live webcam detection using YOLO — detections are confirmed after 1.5 s of "
    "stability. Voice feedback is provided via your browser's speech synthesis."
)

with st.sidebar:
    st.header("Controls")

    model_source = st.radio(
        "Model source",
        ["File path", "Upload .pt file"],
        horizontal=True,
    )

    model_path = None
    if model_source == "File path":
        model_path = st.text_input("Model path (.pt)", value=DEFAULT_MODEL_PATH)
        if model_path and not os.path.isfile(model_path):
            st.warning(f"File not found: {model_path}")
            model_path = None
    else:
        uploaded = st.file_uploader("Upload YOLO model", type=["pt"])
        if uploaded is not None:
            tmp = os.path.join(tempfile.gettempdir(), uploaded.name)
            with open(tmp, "wb") as f:
                f.write(uploaded.getbuffer())
            model_path = tmp
            st.success(f"Model saved to {tmp}")

    st.divider()
    reset_btn = st.button("\U0001f504 Reset Totals", use_container_width=True)
    voice_enabled = st.checkbox("Voice feedback", value=True)

    st.divider()
    st.header("Dashboard")
    dashboard_placeholder = st.empty()

    st.divider()
    with st.expander("Currency classes"):
        for cls, val in sorted(CLASS_VALUES.items()):
            st.text(f"{cls.replace('_', ' '):<16} ₹{val}")

ctx = webrtc_streamer(
    key="coin-detector",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=CoinDetectorProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    },
)

if ctx.video_processor:
    if model_path:
        ctx.video_processor.load_model(model_path)

    if reset_btn:
        ctx.video_processor.tracker.reset()

    while ctx.state.playing:
        snapshot = ctx.video_processor.tracker.get_snapshot()

        with dashboard_placeholder.container():
            col1, col2 = st.columns(2)
            col1.metric("Total", f"₹{snapshot['total_amount']:.2f}")
            col2.metric(
                "Items",
                sum(snapshot["totals"].values()) if snapshot["totals"] else 0,
            )

            if snapshot["totals"]:
                for cls, count in sorted(snapshot["totals"].items()):
                    val = CLASS_VALUES.get(cls, 0)
                    st.write(
                        f"**{cls.replace('_', ' ')}** x{count} "
                        f"= ₹{val * count:.2f}"
                    )

            active = snapshot["detections"]
            if active:
                st.caption("Stabilizing...")
                for cls, info in sorted(active.items()):
                    status = "✅ Confirmed" if info["confirmed"] else "Detecting..."
                    st.progress(info["progress"], text=f"{cls.replace('_', ' ')} — {status}")

        if voice_enabled:
            speak_in_browser(snapshot["tts_messages"])

        time.sleep(0.5)
else:
    st.info("Click **START** above to begin detecting coins and currency.")
