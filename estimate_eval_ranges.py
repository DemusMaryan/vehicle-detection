"""Group scored boxes into approximate ranges under an explicit camera assumption."""

import argparse
import json
import math
from pathlib import Path

from evaluate_vehicle import read_labels


def estimate(report, reference, width, height, hfov, length):
    focal = width / (2 * math.tan(math.radians(hfov / 2)))
    groups = {"0–200 m": [], "200–400 m": [], "over 400 m": []}
    first_visible = {group: {} for group in groups}
    first_detected = {group: {} for group in groups}
    false_positives = dict.fromkeys(groups, 0)

    def distance(box):
        x1, y1, x2, y2 = box
        pixels = max((x2 - x1) * width, (y2 - y1) * height)
        return focal * length / pixels

    def band(meters):
        if meters < 200:
            return "0–200 m"
        return "200–400 m" if meters <= 400 else "over 400 m"

    for stem, boxes in reference.items():
        index = int(stem.rsplit("_", 1)[1])
        found = {p["target"] for p in report["eval_predictions"][stem] if p["target"] is not None}
        for i, (box, track) in enumerate(boxes):
            meters = distance(box)
            group = band(meters)
            groups[group].append((meters, i in found))
            if track is not None:
                first_visible[group].setdefault(track, index)
                if i in found:
                    first_detected[group].setdefault(track, index)
        for detection in report["eval_predictions"][stem]:
            if detection["target"] is None:
                false_positives[band(distance(detection["xyxyn"]))] += 1

    fps = report["eval_unbanded"]["fps"]
    seconds = report["eval_unbanded"]["observed_seconds"]
    rows = {}
    for group, targets in groups.items():
        tp = sum(found for _, found in targets)
        fp = false_positives[group]
        elapsed = [(i - first_visible[group][track]) / fps for track, i in first_detected[group].items()]
        distances = [d for d, _ in targets]
        rows[group] = {
            "reference_boxes": len(targets),
            "tp": tp,
            "fp": fp,
            "fn": len(targets) - tp,
            "detection_rate": tp / len(targets) if targets else None,
            "precision": tp / (tp + fp) if targets and (tp + fp) else None,
            "false_alarms_per_min": fp * 60 / seconds if targets else None,
            "reference_tracks": len(first_visible[group]),
            "detected_tracks": len(first_detected[group]),
            "mean_time_to_detection_s": sum(elapsed) / len(elapsed) if elapsed else None,
            "estimated_reference_range_m": [min(distances), max(distances)] if distances else None,
        }
    return {
        "width_px": width,
        "height_px": height,
        "assumed_horizontal_fov_deg": hfov,
        "reference_length_m": length,
        "assumed_focal_length_px": focal,
        "bands": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--hfov", type=float, required=True)
    parser.add_argument("--reference-length", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.width, args.height, args.reference_length) <= 0 or not 0 < args.hfov < 180:
        parser.error("Use positive dimensions and a field of view between 0 and 180 degrees.")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    reference = read_labels(args.labels, "test", sorted(report["eval_predictions"]))
    result = estimate(report, reference, args.width, args.height, args.hfov, args.reference_length)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
