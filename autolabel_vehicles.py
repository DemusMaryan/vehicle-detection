from pathlib import Path

from ultralytics import YOLO


CLIPS = ("A", "B", "C", "D", "eval")
VEHICLES = {"car", "motorcycle", "bus", "truck"}
WEIGHTS = "yolo11s.pt"
IMAGE_SIZE = 960
CONFIDENCE = 0.15


def main():
    frames_by_clip = {
        clip: sorted((Path("frames") / clip).glob("frame_*.jpg")) for clip in CLIPS
    }
    for clip, frames in frames_by_clip.items():
        if not frames:
            raise SystemExit(f"No JPEG frames found in frames/{clip}.")

    model = YOLO(WEIGHTS)
    class_ids = [class_id for class_id, name in model.names.items() if name in VEHICLES]
    if len(class_ids) != len(VEHICLES):
        raise SystemExit("The model must include car, motorcycle, bus and truck classes.")

    print(f"Model: {WEIGHTS}, image size: {IMAGE_SIZE}, confidence: {CONFIDENCE}", flush=True)
    for clip, frames in frames_by_clip.items():
        label_dir = Path("labels_raw") / clip
        label_dir.mkdir(parents=True, exist_ok=True)
        box_count = 0
        empty_count = 0
        for frame in frames:
            result, = model.predict(
                source=str(frame),
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                classes=class_ids,
                verbose=False,
            )
            boxes = result.boxes.xywhn.cpu().tolist() if result.boxes is not None else []
            lines = [
                f"0 {center_x:.8f} {center_y:.8f} {width:.8f} {height:.8f}\n"
                for center_x, center_y, width, height in boxes
                if width > 0 and height > 0
            ]
            (label_dir / frame.with_suffix(".txt").name).write_text("".join(lines), encoding="ascii")
            box_count += len(lines)
            empty_count += not lines

        print(
            f"{clip}: {len(frames)} frames, {box_count} boxes, {empty_count} empty frames",
            flush=True,
        )


if __name__ == "__main__":
    main()
