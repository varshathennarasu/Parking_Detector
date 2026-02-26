import streamlit as st
import tempfile
import json
import os
import cv2
from parking_detector import process_video

st.set_page_config(page_title="Parking Spot Detector", layout="wide")

st.title("Parking Spot Detection")
st.caption("Upload a parking lot video and a mask to detect available parking spots.")

# ---------------- UI ----------------
col1, col2 = st.columns(2)

with col1:
    video_file = st.file_uploader(
        "Upload parking video (.mp4)",
        type=["mp4", "mov", "m4v"]
    )

with col2:
    mask_file = st.file_uploader(
        "Upload parking mask (.png)",
        type=["png"]
    )

step = st.slider(
    "Update every N frames (speed vs accuracy)",
    min_value=5, max_value=120, value=30, step=5
)

diff_thresh = st.slider(
    "Motion threshold (skip unchanged spots)",
    min_value=0.0, max_value=1.0, value=0.4, step=0.05
)

# ---------------- RUN ----------------
if video_file and mask_file:
    st.success("Files ready. Click Run Detection.")

    if st.button("Run Detection"):
        with st.spinner("Processing video..."):

            # Save uploaded files
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as vtmp:
                vtmp.write(video_file.read())
                video_path = vtmp.name

            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as mtmp:
                mtmp.write(mask_file.read())
                mask_path = mtmp.name

            out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name

            out_video, stats = process_video(
                video_path=video_path,
                mask_path=mask_path,
                out_path=out_path,
                step=step,
                diff_thresh=diff_thresh
            )

        # ---------------- RESULTS ----------------
        st.subheader("Detection Results")

        st.write("Annotated video size (bytes):", os.path.getsize(out_video))

        # -------- FRAME PREVIEW (GUARANTEED DISPLAY) --------
        st.subheader("Frame Preview")

        cap = cv2.VideoCapture(out_video)
        preview_frames = []

        while len(preview_frames) < 30:
            ret, frame = cap.read()
            if not ret:
                break
            preview_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        cap.release()

        if preview_frames:
            idx = st.slider(
                "Preview frame",
                0,
                len(preview_frames) - 1,
                0
            )
            st.image(preview_frames[idx], use_column_width=True)
        else:
            st.error("No frames extracted from output video.")

        # -------- STATS --------
        st.subheader("Availability Over Time")

        if stats:
            available = [s["available"] for s in stats]
            st.line_chart({"available_spots": available})

        # -------- DOWNLOADS --------
        st.subheader("Downloads")

        st.download_button(
            "Download annotated video",
            open(out_video, "rb"),
            file_name="annotated_parking_output.mp4"
        )

        st.download_button(
            "Download stats (JSON)",
            data=json.dumps(stats, indent=2),
            file_name="parking_stats.json",
            mime="application/json"
        )
