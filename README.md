# Cross-Camera Person Tracker

Python/OpenCV tracker for following a person across sequential camera clips.

The tracker uses YOLO person detections with ByteTrack for per-camera tracking, then keeps IDs stable across camera boundaries using adaptive clothing color profiles. When a person is matched in a later camera, their appearance profile is updated so the next camera can match against the latest confirmed view instead of only the first clip.

## Requirements

- Python 3.10+
- OpenCV
- NumPy
- Ultralytics YOLO

Install dependencies:

```bash
pip install -r requirements.txt
```

The default model is `yolov8n.pt`. Keep it in this directory, or let Ultralytics download it when the script runs.

## Run

Run the three-camera sequence:

```bash
python3 person_tracker.py --sequence cam1.mp4 cam2.mp4 cam3.mp4 --output outputs/vid_sequence_3cam_fixed.mp4
```

Run a two-camera sequence:

```bash
python3 person_tracker.py --sequence vid1.mp4 vid2.mp4 --output outputs/vid_sequence_fixed.mp4
```

Run with a custom cross-camera match threshold:

```bash
python3 person_tracker.py --sequence cam1.mp4 cam2.mp4 cam3.mp4 --output outputs/vid_sequence_3cam_fixed.mp4 --match-thresh 0.64
```

Higher `--match-thresh` values reduce false matches but may miss harder same-person matches. Lower values match more aggressively.

## Outputs

The script writes:

- Annotated video: the path passed to `--output`
- Telemetry JSON: the same output path with `.json`

Example:

```text
outputs/vid_sequence_3cam_fixed.mp4
outputs/vid_sequence_3cam_fixed.json
```

## Verification

Run the lightweight pipeline check:

```bash
python3 test_tracker.py
```

This verifies that the tracker can create an output video and telemetry JSON.
