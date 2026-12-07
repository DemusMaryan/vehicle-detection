"""Select confidence on clip D, then score the independently reviewed eval segment."""

import argparse
import json
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image
from ultralytics import YOLO


MIN_CONF = 0.001
MATCH_IOU = 0.50
NMS_IOU = 0.70
THRESHOLDS = (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.025,
              0.05, 0.10, 0.15, 0.25, 0.50)


def read_labels(archive_path, split, stems):
    frames = {}
    prefix = f"labels/{split}/"
    with ZipFile(archive_path) as archive:
        entries = set(archive.namelist())
        for stem in stems:
            entry = f"{prefix}{stem}.txt"
            if entry not in entries:
                raise ValueError(f"Missing {entry} in {archive_path}")
            frames[stem] = []
            for line in archive.read(entry).decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                values = line.split()
                if len(values) not in (5, 6) or int(values[0]) != 0:
                    raise ValueError(f"Invalid vehicle annotation in {entry}: {line}")
                x, y, w, h = map(float, values[1:5])
                box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
                track = int(values[5]) if len(values) == 6 else None
                frames[stem].append((box, track))
    return frames


def predict(model, archive_path, stems, args, confidence):
    predictions = {}
    with ZipFile(archive_path) as archive:
        images_by_name = {}
        for entry in archive.namelist():
            name = PurePosixPath(entry)
            if name.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if name.stem in images_by_name:
                raise ValueError(f"Duplicate image stem in {archive_path}: {name.stem}")
            images_by_name[name.stem] = entry

        for start in range(0, len(stems), args.batch):
            chunk = stems[start:start + args.batch]
            images = []
            for stem in chunk:
                entry = images_by_name.get(stem) or images_by_name.get(stem.removeprefix("eval_"))
                if entry is None:
                    raise ValueError(f"Missing image for {stem} in {archive_path}")
                with Image.open(BytesIO(archive.read(entry))) as image:
                    images.append(image.convert("RGB"))
            results = model.predict(
                source=images,
                imgsz=args.imgsz,
                conf=confidence,
                iou=NMS_IOU,
                max_det=300,
                device=args.device,
                rect=False,
                verbose=False,
            )
            for stem, result in zip(chunk, results, strict=True):
                boxes = result.boxes.xyxyn.cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                predictions[stem] = sorted(zip(scores, boxes), key=lambda pair: -pair[0])
    return predictions


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / total if total > 0 else 0.0


def match_frames(truth, predictions):
    matched = {}
    for stem, targets in truth.items():
        available = set(range(len(targets)))
        frame = []
        for score, box in predictions[stem]:
            ranked = ((iou(box, targets[i][0]), -i) for i in available)
            overlap, negative_index = max(ranked, default=(0.0, 0))
            target = -negative_index if overlap >= MATCH_IOU else None
            if target is not None:
                available.remove(target)
            frame.append({"score": score, "xyxyn": box, "target": target})
        matched[stem] = frame
    return matched


def score_result(matched, count, confidence):
    kept = [item for frame in matched.values() for item in frame if item["score"] >= confidence]
    tp = sum(item["target"] is not None for item in kept)
    detections = len(kept)
    return {
        "confidence": confidence,
        "reference_boxes": count,
        "detections": detections,
        "tp": tp,
        "fp": detections - tp,
        "fn": count - tp,
        "precision": tp / detections if detections else None,
        "detection_rate": tp / count if count else None,
        "f1": 2 * tp / (count + detections) if count + detections else None,
    }


def time_to_detection(truth, matched, confidence, fps):
    starts = {}
    first_matches = {}
    for stem, targets in truth.items():
        frame_index = int(stem.rsplit("_", 1)[1])
        for _, track in targets:
            if track is not None:
                starts.setdefault(track, frame_index)
        for item in matched[stem]:
            if item["score"] < confidence or item["target"] is None:
                continue
            track = targets[item["target"]][1]
            if track is not None:
                first_matches.setdefault(track, frame_index)
    return [
        {
            "track": track,
            "first_reviewed_visible_frame": start,
            "first_detected_frame": first_matches.get(track),
            "seconds": (first_matches[track] - start) / fps if track in first_matches else None,
        }
        for track, start in sorted(starts.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--val-frames", required=True, type=Path)
    parser.add_argument("--eval-frames", required=True, type=Path)
    parser.add_argument("--val-labels", type=Path, default=Path("val_checked.zip"))
    parser.add_argument("--eval-labels", type=Path, default=Path("eval_checked.zip"))
    parser.add_argument("--eval-fps", required=True, type=float)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("vehicle_eval.json"))
    args = parser.parse_args()
    if not args.eval_fps > 0 or args.batch < 1:
        parser.error("Use positive --eval-fps and --batch values.")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output filename.")

    val = read_labels(args.val_labels, "val", [f"D_frame_{i:05d}" for i in range(24)])
    model = YOLO(args.weights)
    val_match = match_frames(val, predict(model, args.val_frames, list(val), args, MIN_CONF))
    trials = [score_result(val_match, sum(map(len, val.values())), conf) for conf in THRESHOLDS]
    selected = max(trials, key=lambda row: (row["f1"], row["confidence"]))
    confidence = selected["confidence"]
    print(f"Selected on D: conf={confidence}, F1={selected['f1']:.6f}", flush=True)

    evaluation = read_labels(args.eval_labels, "test", [f"eval_frame_{i:05d}" for i in range(26)])
    # Use the same candidate floor for D and eval so the tie-breaking path is consistent.
    predicted = predict(model, args.eval_frames, list(evaluation), args, MIN_CONF)
    matches = match_frames(evaluation, predicted)
    metrics = score_result(matches, sum(map(len, evaluation.values())), confidence)
    metrics["frames"] = len(evaluation)
    metrics["fps"] = args.eval_fps
    metrics["observed_seconds"] = len(evaluation) / args.eval_fps
    metrics["false_alarms_per_min"] = metrics["fp"] * 60 / metrics["observed_seconds"]
    report = {
        "weights": args.weights.name,
        "imgsz": args.imgsz,
        "iou": MATCH_IOU,
        "nms_iou": NMS_IOU,
        "D_val": selected,
        "D_val_trials": trials,
        "eval_unbanded": metrics,
        "tracks": time_to_detection(evaluation, matches, confidence, args.eval_fps),
        "eval_predictions": {
            stem: [item for item in frame if item["score"] >= confidence]
            for stem, frame in matches.items()
        },
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(metrics, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
