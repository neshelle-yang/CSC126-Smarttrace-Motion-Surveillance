"""SmartTrace: YOLOv8 person detection and tracking with behavioral alerts."""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

from rules import RuleEngine

GREEN, RED = (0, 255, 0), (0, 0, 255)


def draw_box(image, box, label, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def save_evidence(clean_frame, box, track_id, rule, out_dir):
    stamp = datetime.now()
    image = clean_frame.copy()
    draw_box(image, box, f"ID {track_id}", RED)
    cv2.putText(image, f"EVIDENCE: {rule.upper()} ({stamp:%Y-%m-%d %H:%M:%S})",
                (20, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2)

    folder = out_dir / rule
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{rule}_id{track_id}_{stamp:%Y%m%d_%H%M%S_%f}.jpg"
    if not cv2.imwrite(str(path), image):
        print(f"[ERROR] Could not save {path}")
        return

    log = out_dir / "events.csv"
    is_new = not log.exists()
    with log.open("a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["time", "rule", "track_id", "image"])
        writer.writerow([stamp.isoformat(timespec="seconds"), rule, track_id, path])
    print(f"[ALERT] {rule} by ID {track_id}: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="best.pt", help="trained YOLOv8 weights")
    parser.add_argument("--source", default="0", help="webcam number or video file")
    parser.add_argument("--conf", type=float, default=0.4, help="minimum confidence")
    args = parser.parse_args()

    model = YOLO(args.weights)
    people = [i for i, name in model.names.items() if name.lower() == "person"]
    if not people:
        raise SystemExit(f"No 'person' class in the model. Classes: {model.names}")

    is_camera = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_camera else args.source)
    if not cap.isOpened():
        raise SystemExit("Error: could not open video source.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    engine = RuleEngine()
    out_dir = Path("snapshots")
    window = "SmartTrace"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    frame_number = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_number += 1
        # Video files use their own timeline, so slow computers don't distort timers
        now = time.monotonic() if is_camera else frame_number / fps

        frame = cv2.resize(frame, (640, 480))
        clean = frame.copy()
        result = model.track(frame, persist=True, classes=people, conf=args.conf,
                             tracker="bytetrack.yaml", verbose=False)[0]

        if result.boxes.id is not None:
            for xyxy, track_id, conf in zip(result.boxes.xyxy.tolist(),
                                            result.boxes.id.int().tolist(),
                                            result.boxes.conf.tolist()):
                box = tuple(int(v) for v in xyxy)
                center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                track, new_alerts = engine.update(track_id, center, now)

                for rule in new_alerts:
                    save_evidence(clean, box, track_id, rule, out_dir)

                status = ", ".join(sorted(track.alerted)).upper()
                label = f"ID {track_id} {conf:.2f} {status}"
                draw_box(frame, box, label, RED if status else GREEN)

        cv2.putText(frame, f"{datetime.now():%Y-%m-%d %H:%M:%S}", (20, 440),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(window, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
