import cv2
import numpy as np
from util import get_parking_spots_bboxes, empty_or_not

def calc_diff(im1, im2):
    return np.abs(np.mean(im1) - np.mean(im2))

def process_video(
    video_path,
    mask_path,
    out_path="output.mp4",
    step=30,
    diff_thresh=0.4
):
    mask = cv2.imread(mask_path, 0)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ---------- VIDEO WRITER (HARD FAILSAFE) ----------
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    if not writer.isOpened():
        out_path = out_path.replace(".mp4", ".avi")
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    if not writer.isOpened():
        raise RuntimeError("VideoWriter failed to open (codec issue)")

    # ---------- SPOT EXTRACTION ----------
    connected_components = cv2.connectedComponentsWithStats(mask, 4, cv2.CV_32S)
    spots = get_parking_spots_bboxes(connected_components)

    spots_status = [None for _ in spots]
    diffs = [0.0 for _ in spots]
    previous_frame = None

    frame_nmr = 0
    stats = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # compute diffs
        if frame_nmr % step == 0 and previous_frame is not None:
            for i, (x, y, ww, hh) in enumerate(spots):
                cur = frame[y:y + hh, x:x + ww]
                prev = previous_frame[y:y + hh, x:x + ww]
                diffs[i] = calc_diff(cur, prev)

        # update statuses
        if frame_nmr % step == 0:
            if previous_frame is None:
                indices = range(len(spots))
            else:
                maxd = max(diffs) if max(diffs) > 0 else 1.0
                indices = [i for i in range(len(diffs)) if diffs[i] / maxd > diff_thresh]

            for i in indices:
                x, y, ww, hh = spots[i]
                crop = frame[y:y + hh, x:x + ww]
                spots_status[i] = empty_or_not(crop)

            previous_frame = frame.copy()

            available = sum(1 for s in spots_status if s is True)
            stats.append({
                "frame": frame_nmr,
                "available": available,
                "total": len(spots_status)
            })

        # draw boxes
        for i, (x, y, ww, hh) in enumerate(spots):
            status = spots_status[i]
            color = (0, 255, 0) if status else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + ww, y + hh), color, 2)

        # overlay text
        if stats:
            txt = f"Available spots: {stats[-1]['available']} / {stats[-1]['total']}"
        else:
            txt = f"Available spots: 0 / {len(spots_status)}"

        cv2.rectangle(frame, (80, 20), (550, 80), (0, 0, 0), -1)
        cv2.putText(frame, txt, (100, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        writer.write(frame)
        frame_nmr += 1

    cap.release()
    writer.release()

    return out_path, stats
