import argparse
import glob
import json
import math
import re
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np


def natural_sort_key(s):
    """Sort key function for ordering strings containing numbers (e.g., vid1, vid2, vid10)."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", str(s))]


def get_color_for_id(track_id: int):
    """Generate a consistent, visually distinct color (BGR) for a given track ID."""
    np.random.seed(int(track_id) * 97 + 13)
    color = np.random.randint(60, 255, size=3).tolist()
    return (int(color[0]), int(color[1]), int(color[2]))


def draw_styled_box(frame, box, color, label, status_text=None):
    """Draw a modern bounding box with corner markers, label header, and motion badge."""
    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]

    # Main rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    # Sleek tech corner markers
    corner_len = min(18, (x2 - x1) // 4, (y2 - y1) // 4)
    if corner_len > 3:
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, 4, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, 4, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, 4, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, 4, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, 4, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, 4, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, 4, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, 4, cv2.LINE_AA)

    # Top label badge
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    label_y = max(th + 10, y1 - 8)
    bg_x2 = min(w - 4, x1 + tw + 12)
    bg_y1 = max(0, label_y - th - 8)
    bg_y2 = label_y + 4

    cv2.rectangle(frame, (x1, bg_y1), (bg_x2, bg_y2), color, -1)
    cv2.putText(frame, label, (x1 + 6, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2, cv2.LINE_AA)

    # Bottom status tag
    if status_text:
        (sw, sh), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        stat_y1 = min(h - 4, y2 + 4)
        stat_y2 = min(h - 1, y2 + sh + 12)
        stat_x2 = min(w - 4, x1 + sw + 10)
        cv2.rectangle(frame, (x1, stat_y1), (stat_x2, stat_y2), (20, 20, 20), -1)
        cv2.rectangle(frame, (x1, stat_y1), (stat_x2, stat_y2), color, 1)
        cv2.putText(frame, status_text, (x1 + 5, stat_y1 + sh + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)


def draw_dashboard(frame, active_count, total_count, fps, frame_no, total_frames, current_video="", mode_label="YOLO + Color Palette Matching"):
    """Draw top analytics overlay dashboard and bottom video progress bar."""
    h, w = frame.shape[:2]

    # Semi-transparent dark overlay header box
    overlay = frame.copy()
    box_w = min(540, w - 20)
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 120), (15, 18, 24), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    cv2.rectangle(frame, (10, 10), (10 + box_w, 120), (0, 220, 255), 1, cv2.LINE_AA)

    # Header title & Mode & Video Segment
    cv2.putText(frame, "COLOR PALETTE MULTI-PERSON TRACKER", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    vid_info = f"Seq: {current_video}" if current_video else f"Engine: {mode_label}"
    cv2.putText(frame, vid_info, (24, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 180), 1, cv2.LINE_AA)

    # Key statistics
    stat_line1 = f"Active People: {active_count}   |   Unique Tracked People: {total_count}"
    stat_line2 = f"Speed: {fps:.1f} FPS   |   Global Frame: {frame_no}/{max(1, total_frames)}"

    cv2.putText(frame, stat_line1, (24, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 240, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, stat_line2, (24, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 200, 220), 1, cv2.LINE_AA)

    # Bottom progress bar
    if total_frames > 0:
        progress = min(1.0, frame_no / max(1, total_frames))
        bar_margin = 20
        bar_y1 = h - 24
        bar_y2 = h - 14
        cv2.rectangle(frame, (bar_margin, bar_y1), (w - bar_margin, bar_y2), (40, 44, 52), -1)
        cv2.rectangle(frame, (bar_margin, bar_y1), (int(bar_margin + (w - 2 * bar_margin) * progress), bar_y2), (0, 255, 255), -1)


class ColorPaletteExtractor:
    """Extracts normalized HSV color histograms and mean BGR color palettes from person torso crops."""
    @staticmethod
    def extract_palette(crop):
        if crop is None or crop.shape[0] < 15 or crop.shape[1] < 15:
            return None
        h, w = crop.shape[:2]
        torso = crop[int(h * 0.15) : int(h * 0.65), int(w * 0.15) : int(w * 0.85)]
        if torso.size == 0:
            return None
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]).astype("float32")
        hist_sum = float(hist.sum())
        if hist_sum <= 0:
            return None
        hist /= hist_sum
        mean_bgr = np.mean(torso, axis=(0, 1))

        # Color name helper
        mean_hsv = np.mean(hsv, axis=(0, 1))
        hue, sat, val = mean_hsv
        color_name = "Person"
        if val < 75:
            color_name = "Dark"
        elif sat < 40 and val > 160:
            color_name = "White"
        elif sat < 40:
            color_name = "Grey"
        elif hue < 15 or hue > 165:
            color_name = "Red"
        elif 15 <= hue < 35:
            color_name = "Orange/Yellow"
        elif 35 <= hue < 85:
            color_name = "Green"
        elif 85 <= hue < 140:
            color_name = "Blue"

        return {"hist": hist, "mean_bgr": mean_bgr, "color_name": color_name}

    @staticmethod
    def compare_palettes(pal1, pal2):
        if pal1 is None or pal2 is None:
            return 0.0
        corr = (cv2.compareHist(pal1["hist"], pal2["hist"], cv2.HISTCMP_CORREL) + 1.0) / 2.0
        bhatta = 1.0 - cv2.compareHist(pal1["hist"], pal2["hist"], cv2.HISTCMP_BHATTACHARYYA)
        bgr_dist = np.linalg.norm(pal1["mean_bgr"] - pal2["mean_bgr"]) / 441.67
        color_sim = max(0.0, 1.0 - bgr_dist)
        return (
            0.45 * max(0.0, min(1.0, corr))
            + 0.35 * max(0.0, min(1.0, bhatta))
            + 0.20 * color_sim
        )


class PersonTracker:
    def __init__(self, mode="auto", model_name="yolov8n.pt", tracker_type="bytetrack.yaml", conf_thresh=0.35, iou_thresh=0.5, trail_len=45, match_thresh=0.64):
        self.mode = mode
        self.model_name = model_name
        self.tracker_type = tracker_type
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.trail_len = trail_len
        self.match_thresh = match_thresh

        self.trajectories = defaultdict(lambda: deque(maxlen=self.trail_len))
        self.all_seen_ids = set()

        self._init_detector()

    def _init_detector(self):
        if self.mode in ["auto", "yolo"]:
            try:
                print(f"[PersonTracker] Initializing YOLO model ({self.model_name})...")
                self._create_yolo_model()
                self.active_mode = "YOLO + Color Palette Matching"
                return
            except Exception as e:
                print(f"[PersonTracker] Could not load YOLO model ({e})...")

        self.active_mode = "YOLO + Color Palette Matching"

    def _create_yolo_model(self):
        """Create a fresh YOLO instance so tracker state does not leak between passes/cameras."""
        from ultralytics import YOLO
        return YOLO(self.model_name)

    def _track_frame(self, model, frame):
        return model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_type,
            classes=[0],
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            verbose=False,
        )

    @staticmethod
    def _average_palettes(palettes):
        if not palettes:
            return None
        avg_hist = np.mean([p["hist"] for p in palettes], axis=0).astype("float32")
        hist_sum = float(avg_hist.sum())
        if hist_sum <= 0:
            return None
        avg_hist /= hist_sum
        return {
            "hist": avg_hist,
            "mean_bgr": np.mean([p["mean_bgr"] for p in palettes], axis=0),
            "color_name": palettes[len(palettes) // 2]["color_name"],
            "samples": len(palettes),
        }

    @staticmethod
    def _merge_profiles(existing, new_profile):
        existing_samples = int(existing.get("samples", 1))
        new_samples = int(new_profile.get("samples", 1))
        total_samples = existing_samples + new_samples

        merged_hist = (
            existing["hist"] * existing_samples + new_profile["hist"] * new_samples
        ).astype("float32") / total_samples
        hist_sum = float(merged_hist.sum())
        if hist_sum > 0:
            merged_hist /= hist_sum

        merged_mean_bgr = (
            existing["mean_bgr"] * existing_samples + new_profile["mean_bgr"] * new_samples
        ) / total_samples

        return {
            "hist": merged_hist,
            "mean_bgr": merged_mean_bgr,
            "color_name": new_profile.get("color_name", existing.get("color_name", "Person")),
            "samples": total_samples,
        }

    def _update_identity_profiles(self, identity_profiles, raw_profiles, id_map):
        for raw_id, persistent_id in id_map.items():
            if raw_id not in raw_profiles:
                continue
            if persistent_id in identity_profiles:
                identity_profiles[persistent_id] = self._merge_profiles(identity_profiles[persistent_id], raw_profiles[raw_id])
            else:
                identity_profiles[persistent_id] = raw_profiles[raw_id]

    def _build_video_profiles(self, video_path, min_samples=5):
        model = self._create_yolo_model()
        cap = cv2.VideoCapture(video_path)
        raw_palettes = defaultdict(list)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            res = self._track_frame(model, frame)
            if res and len(res) > 0 and res[0].boxes is not None and res[0].boxes.id is not None:
                boxes = res[0].boxes.xyxy.cpu().numpy()
                ids = res[0].boxes.id.int().cpu().numpy()
                for box, tid in zip(boxes, ids):
                    x1, y1, x2, y2 = map(int, box)
                    crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
                    pal = ColorPaletteExtractor.extract_palette(crop)
                    if pal is not None:
                        raw_palettes[int(tid)].append(pal)
        cap.release()

        profiles = {}
        for tid, palettes in raw_palettes.items():
            if len(palettes) >= min_samples:
                profile = self._average_palettes(palettes)
                if profile is not None:
                    profiles[int(tid)] = profile
        return profiles

    def _assign_video_ids(self, raw_profiles, master_profiles, next_person_id, video_name):
        if not master_profiles:
            id_map = {}
            for raw_id in sorted(raw_profiles):
                id_map[raw_id] = next_person_id
                next_person_id += 1
            return id_map, next_person_id

        candidates = []
        for raw_id, profile in raw_profiles.items():
            for master_id, master in master_profiles.items():
                score = ColorPaletteExtractor.compare_palettes(profile, master)
                candidates.append((score, raw_id, master_id))

        id_map = {}
        used_master_ids = set()
        for score, raw_id, master_id in sorted(candidates, reverse=True):
            if score < self.match_thresh or raw_id in id_map or master_id in used_master_ids:
                continue
            id_map[raw_id] = master_id
            used_master_ids.add(master_id)
            print(
                f"[Color Match Success] Video {video_name} Track #{raw_id} -> "
                f"Matched Person #{master_id} (Score: {score:.3f})"
            )

        for raw_id in sorted(raw_profiles):
            if raw_id not in id_map:
                id_map[raw_id] = next_person_id
                print(f"[New Person] Video {video_name} Track #{raw_id} -> Assigned Person #{next_person_id}")
                next_person_id += 1
        return id_map, next_person_id

    def process_sequence(self, input_sources, output_path=None, show=False, save_json=True):
        """Process video sequence with Color Palette Matching across video boundaries."""
        resolved_files = []
        for src in input_sources:
            if "*" in src or "?" in src:
                matches = glob.glob(src)
                resolved_files.extend(matches)
            else:
                resolved_files.append(src)

        resolved_files = sorted(list(set(resolved_files)), key=natural_sort_key)
        if not resolved_files:
            raise RuntimeError(f"No valid video files found: {input_sources}")

        print(f"[PersonTracker] Multi-video sequence order: {[Path(f).name for f in resolved_files]}")

        # STEP 1: Pass 1 - Build Master Color Palette Profiles from vid1.
        # Each profiling/rendering pass uses a fresh YOLO instance. ByteTrack state
        # is frame-sequential, so carrying it across cameras creates false IDs.
        first_video = resolved_files[0]
        print(f"[PersonTracker Color-Palette Engine] Building Master Color Palette Profiles from {Path(first_video).name}...")
        first_video_profiles = self._build_video_profiles(first_video)
        identity_profiles = dict(first_video_profiles)
        for tid, profile in first_video_profiles.items():
            print(
                f"[Master Color Bank] Registered Person #{tid}: "
                f"Color Palette BGR={profile['mean_bgr'].astype(int)} ({profile['color_name']}, {profile['samples']} samples)"
            )

        # STEP 2: Sequential Rendering & Cross-Video Color Matching
        video_metas = []
        total_sequence_frames = 0
        fps = 30.0
        sample_width, sample_height = None, None

        for vfile in resolved_files:
            cap = cv2.VideoCapture(vfile)
            if cap.isOpened():
                c_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                c_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                c_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                c_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                total_sequence_frames += c_frames
                fps = c_fps
                if sample_width is None:
                    sample_width, sample_height = c_w, c_h
                video_metas.append({"file": vfile, "frames": c_frames, "width": c_w, "height": c_h, "fps": c_fps})
                cap.release()

        writer = None
        if output_path:
            out_dir = Path(output_path).parent
            out_dir.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (sample_width, sample_height))
            print(f"[PersonTracker] Combined sequence output will be saved to: {output_path}")

        json_records = []
        global_frame_no = 0
        start_time = time.time()
        curr_fps = fps

        next_person_id = max(identity_profiles.keys(), default=0) + 1

        for v_idx, meta in enumerate(video_metas, 1):
            vfile = meta["file"]
            vname = Path(vfile).name
            print(f"[PersonTracker] Processing & rendering sequence video [{v_idx}/{len(video_metas)}]: {vname}...")
            if v_idx == 1:
                video_profiles = first_video_profiles
                video_id_map = {raw_id: raw_id for raw_id in first_video_profiles}
            else:
                print(f"[PersonTracker Color-Palette Engine] Building profiles for {vname} before association...")
                video_profiles = self._build_video_profiles(vfile)
                video_id_map, next_person_id = self._assign_video_ids(video_profiles, identity_profiles, next_person_id, vname)
                self._update_identity_profiles(identity_profiles, video_profiles, video_id_map)

            render_model = self._create_yolo_model()
            cap = cv2.VideoCapture(vfile)
            local_frame_no = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break

                t0 = time.time()
                global_frame_no += 1
                local_frame_no += 1

                if frame.shape[1] != sample_width or frame.shape[0] != sample_height:
                    frame = cv2.resize(frame, (sample_width, sample_height))

                detections_this_frame = []
                active_ids = set()

                results = self._track_frame(render_model, frame)

                if results and len(results) > 0 and results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    track_ids = results[0].boxes.id.int().cpu().numpy()
                    confs = results[0].boxes.conf.cpu().numpy()

                    for box, raw_tid, conf in zip(boxes, track_ids, confs):
                        raw_tid = int(raw_tid)
                        x1, y1, x2, y2 = map(int, box)
                        crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]

                        if raw_tid not in video_id_map:
                            video_id_map[raw_tid] = next_person_id
                            print(f"[New Person] Video {vname} Track #{raw_tid} -> Assigned Person #{next_person_id}")
                            next_person_id += 1
                        persistent_id = video_id_map[raw_tid]

                        active_ids.add(persistent_id)
                        self.all_seen_ids.add(persistent_id)

                        cx = int((x1 + x2) / 2.0)
                        cy = int((y1 + y2) / 2.0)
                        bottom_center = (cx, int(y2))

                        self.trajectories[persistent_id].append(bottom_center)
                        pts = self.trajectories[persistent_id]

                        # Motion status
                        status_text = "Stationary"
                        speed_px = 0.0
                        if len(pts) >= 5:
                            dx = pts[-1][0] - pts[-5][0]
                            dy = pts[-1][1] - pts[-5][1]
                            dist = math.hypot(dx, dy)
                            speed_px = dist / 5.0
                            if speed_px > 1.8:
                                status_text = f"Moving ({speed_px:.1f} px/f)"

                        # Draw motion trail
                        color = get_color_for_id(persistent_id)
                        for i in range(1, len(pts)):
                            if pts[i - 1] is None or pts[i] is None: continue
                            thickness = int(np.sqrt(self.trail_len / float(i + 1)) * 2.2)
                            cv2.line(frame, pts[i - 1], pts[i], color, max(1, thickness), cv2.LINE_AA)

                        label = f"Person #{persistent_id}"
                        draw_styled_box(frame, [x1, y1, x2, y2], color, label, status_text=status_text)

                        detections_this_frame.append({
                            "persistent_track_id": persistent_id,
                            "raw_track_id": raw_tid,
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                            "confidence": float(conf),
                            "centroid": [cx, cy],
                            "motion_status": status_text,
                            "speed_px": float(speed_px),
                        })

                dt = time.time() - t0
                curr_fps = 0.9 * curr_fps + 0.1 * (1.0 / max(0.001, dt))

                draw_dashboard(
                    frame,
                    active_count=len(active_ids),
                    total_count=len(self.all_seen_ids),
                    fps=curr_fps,
                    frame_no=global_frame_no,
                    total_frames=total_sequence_frames,
                    current_video=f"{vname} ({v_idx}/{len(video_metas)})",
                    mode_label=self.active_mode,
                )

                json_records.append({
                    "global_frame": global_frame_no,
                    "video_source": vname,
                    "video_frame": local_frame_no,
                    "active_people": len(active_ids),
                    "detections": detections_this_frame,
                })

                if writer:
                    writer.write(frame)

                if show:
                    cv2.imshow("Color Palette Multi-Person Tracker", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            cap.release()

        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()

        elapsed = time.time() - start_time
        print(f"[PersonTracker] Completed sequence in {elapsed:.2f}s ({global_frame_no} global frames processed). Total unique persistent people: {len(self.all_seen_ids)}")

        if save_json and output_path:
            json_path = Path(output_path).with_suffix(".json")
            summary = {
                "sequence_files": [Path(f).name for f in resolved_files],
                "total_global_frames": global_frame_no,
                "fps": fps,
                "engine": self.active_mode,
                "total_unique_persistent_people": len(self.all_seen_ids),
                "frame_logs": json_records,
            }
            json_path.write_text(json.dumps(summary, indent=2))
            print(f"[PersonTracker] Sequence telemetry saved to: {json_path}")

        return json_records

    def process_video(self, source_path, output_path=None, show=False, save_json=True):
        return self.process_sequence([str(source_path)], output_path=output_path, show=show, save_json=save_json)


def main():
    parser = argparse.ArgumentParser(description="Color Palette Multi-Person Cross-Frame Tracker")
    parser.add_argument("--sequence", type=str, nargs="+", help="Sequential video files or pattern (e.g. vid1.mp4 vid2.mp4 or vid*.mp4)")
    parser.add_argument("--source", type=str, help="Single input video file or webcam index (e.g. 0)")
    parser.add_argument("--output", type=str, default="outputs/vid_sequence_tracked.mp4", help="Path to save annotated output video")
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "yolo", "hog"], help="Detection engine mode")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model variant")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"], help="Tracker algorithm")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold")
    parser.add_argument("--trail-len", type=int, default=45, help="Length of trajectory trail")
    parser.add_argument("--match-thresh", type=float, default=0.64, help="Cross-video color match threshold")
    parser.add_argument("--show", action="store_true", help="Show live window")
    parser.add_argument("--no-json", action="store_true", help="Disable telemetry JSON export")

    args = parser.parse_args()

    if not args.sequence and not args.source:
        parser.error("Either --sequence (e.g. vid1.mp4 vid2.mp4) or --source must be provided!")

    input_sources = args.sequence if args.sequence else [args.source]

    tracker = PersonTracker(
        mode=args.mode,
        model_name=args.model,
        tracker_type=args.tracker,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        trail_len=args.trail_len,
        match_thresh=args.match_thresh,
    )

    tracker.process_sequence(input_sources=input_sources, output_path=args.output, show=args.show, save_json=not args.no_json)


if __name__ == "__main__":
    main()
