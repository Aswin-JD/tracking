import json
import sys
from pathlib import Path
import cv2
import numpy as np

# Ensure person_tracker is importable
sys.path.insert(0, str(Path(__file__).parent))
from person_tracker import PersonTracker


def create_synthetic_test_video(output_path, num_frames=80, width=640, height=480):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, 20.0, (width, height))

    # Generate synthetic frames with moving shapes
    for i in range(num_frames):
        frame = np.ones((height, width, 3), dtype=np.uint8) * 220

        # Person 1 moving left to right
        x1 = 40 + i * 6
        y1 = 140
        cv2.rectangle(frame, (x1, y1), (x1 + 60, y1 + 160), (50, 50, 200), -1)
        cv2.circle(frame, (x1 + 30, y1 - 20), 25, (50, 50, 200), -1)

        # Person 2 moving right to left
        x2 = 520 - i * 5
        y2 = 180
        cv2.rectangle(frame, (x2, y2), (x2 + 70, y2 + 170), (200, 50, 50), -1)
        cv2.circle(frame, (x2 + 35, y2 - 25), 28, (200, 50, 50), -1)

        writer.write(frame)

    writer.release()
    print(f"Created synthetic video: {output_path}")


def main():
    test_video = "test_synthetic.mp4"
    test_output = "outputs/test_synthetic_tracked.mp4"
    create_synthetic_test_video(test_video)

    print("Running PersonTracker verification in YOLO/color matching mode...")
    tracker = PersonTracker(mode="yolo", conf_thresh=0.25)
    records = tracker.process_video(source_path=test_video, output_path=test_output, show=False, save_json=True)

    json_path = Path(test_output).with_suffix(".json")

    assert Path(test_output).exists(), f"Output video {test_output} was not created!"
    assert json_path.exists(), f"Output JSON {json_path} was not created!"

    data = json.loads(json_path.read_text())
    assert "frame_logs" in data, "JSON telemetry missing frame_logs"
    print(f"VERIFICATION SUCCESSFUL!")
    print(f"Engine: {data['engine']}")
    print(f"Processed: {data['total_global_frames']} frames")
    print(f"Unique People Tracked: {data['total_unique_persistent_people']}")
    print(f"Output Video: {test_output}")
    print(f"Telemetry File: {json_path}")


if __name__ == "__main__":
    main()
