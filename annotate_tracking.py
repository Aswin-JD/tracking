import argparse
import json
from pathlib import Path

import cv2
import numpy as np


VIDEOS = [
    ("new-cam1.mp4", "cam1_tracked.mp4", "CAM 1", "Person-01"),
    ("new-cam2.mp4", "cam2_tracked.mp4", "CAM 2", "Person-01"),
    ("new-cam3.mp4", "cam3_tracked.mp4", "CAM 3", "Person-01"),
]

STATIC_VIDEOS = [
    ("stabilized/cam1_static.mp4", "cam1_static_tracked.mp4", "CAM 1", "Person-01"),
    ("stabilized/cam2_static.mp4", "cam2_static_tracked.mp4", "CAM 2", "Person-01"),
    ("stabilized/cam3_static.mp4", "cam3_static_tracked.mp4", "CAM 3", "Person-01"),
]


def clamp(value, low, high):
    return int(max(low, min(high, value)))


def red_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 55, 35])
    upper1 = np.array([12, 255, 255])
    lower2 = np.array([168, 55, 35])
    upper2 = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def candidate_boxes(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    h, w = mask.shape[:2]
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 350:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 12 or bh < 18:
            continue
        aspect = bh / max(1, bw)
        if aspect < 0.7:
            continue
        # Ignore red objects touching the image floor that are wider than a torso.
        if y + bh > h * 0.82 and bw > 90:
            continue
        boxes.append((x, y, bw, bh, area))
    return boxes


def select_candidate(candidates, last_center):
    if not candidates:
        return None
    if last_center is None:
        # Prefer the dominant torso region. Small high red signs can have a
        # human-like aspect ratio, but they are much smaller than the shirt.
        return sorted(candidates, key=lambda b: (-b[4], b[1]))[0]
    lx, ly = last_center
    return min(
        candidates,
        key=lambda b: ((b[0] + b[2] / 2 - lx) ** 2 + (b[1] + b[3] / 2 - ly) ** 2) - b[4] * 0.2,
    )


def expand_to_person_box(torso, frame_shape):
    h, w = frame_shape[:2]
    x, y, bw, bh, _ = torso
    cx = x + bw / 2
    top = y - bh * 0.65
    bottom = y + bh * 2.25
    box_h = bottom - top
    box_w = max(bw * 2.4, box_h * 0.38)
    left = cx - box_w / 2
    right = cx + box_w / 2
    top = clamp(top, 0, h - 1)
    bottom = clamp(bottom, top + 2, h - 1)
    left = clamp(left, 0, w - 1)
    right = clamp(right, left + 2, w - 1)
    return [left, top, right, bottom]


def smooth_box(prev_box, new_box, alpha=0.68):
    if prev_box is None:
        return new_box
    return [int(alpha * n + (1 - alpha) * p) for p, n in zip(prev_box, new_box)]


def draw_hud(frame, box, camera_label, track_id, frame_no, total_frames):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    color = (0, 255, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)

    label = f"{track_id}  |  {camera_label}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    label_y = max(34, y1 - 10)
    cv2.rectangle(frame, (x1, label_y - th - 14), (min(w - 8, x1 + tw + 16), label_y + 6), (0, 0, 0), -1)
    cv2.putText(frame, label, (x1 + 8, label_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2, cv2.LINE_AA)

    cv2.rectangle(frame, (20, 18), (390, 112), (0, 0, 0), -1)
    cv2.putText(frame, camera_label, (40, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "Cross-camera tracking demo", (40, 91), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (210, 230, 255), 2, cv2.LINE_AA)

    progress = frame_no / max(1, total_frames - 1)
    cv2.rectangle(frame, (40, h - 38), (w - 40, h - 26), (40, 40, 40), -1)
    cv2.rectangle(frame, (40, h - 38), (int(40 + (w - 80) * progress), h - 26), (0, 255, 255), -1)


def annotate_video(src, dst, camera_label, track_id):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {src}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(dst, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create {dst}")

    last_center = None
    last_box = None
    missed = 0
    detections = []
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        mask = red_mask(frame)
        selected = select_candidate(candidate_boxes(mask), last_center)
        if selected is not None:
            raw_box = expand_to_person_box(selected, frame.shape)
            box = smooth_box(last_box, raw_box)
            last_center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            last_box = box
            missed = 0
        elif last_box is not None and missed < int(fps * 0.8):
            box = last_box
            missed += 1
        else:
            box = [0, 0, 1, 1]

        draw_hud(frame, box, camera_label, track_id, frame_no, total)
        writer.write(frame)
        detections.append({"frame": frame_no, "box": box})
        frame_no += 1

    cap.release()
    writer.release()
    return {"src": src, "dst": dst, "frames": frame_no, "fps": fps, "detections": detections}


def main():
    parser = argparse.ArgumentParser(description="Annotate tracking videos (HSV target or AI multi-person)")
    parser.add_argument("--static", action="store_true", help="annotate stabilized fixed-camera clips")
    parser.add_argument("--multi-person", action="store_true", help="use AI YOLO+ByteTrack multi-person tracker instead of HSV red mask tracker")
    args = parser.parse_args()

    videos = STATIC_VIDEOS if args.static else VIDEOS
    out_dir = Path("outputs_static" if args.static else "outputs")
    out_dir.mkdir(exist_ok=True)

    if args.multi-person:
        from person_tracker import PersonTracker
        print("[annotate_tracking] Running AI Multi-Person Tracker...")
        tracker = PersonTracker(model_name="yolov8n.pt", tracker_type="bytetrack.yaml")
        for src, dst, camera_label, track_id in videos:
            out_file = out_dir / f"ai_{dst}"
            print(f"[annotate_tracking] Processing {src} -> {out_file}")
            if Path(src).exists():
                tracker.process_video(source_path=src, output_path=str(out_file))
            else:
                print(f"[annotate_tracking] Warning: Input video {src} not found. Skipping.")
    else:
        reports = []
        for src, dst, camera_label, track_id in videos:
            if Path(src).exists():
                reports.append(annotate_video(src, str(out_dir / dst), camera_label, track_id))
            else:
                print(f"[annotate_tracking] Warning: Input video {src} not found. Skipping.")
        if reports:
            (out_dir / "tracking_report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()

