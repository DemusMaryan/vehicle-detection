"""Evaluate the supplemental clip with the settings selected on validation clip D."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from ultralytics import YOLO

from estimate_eval_ranges import estimate
from evaluate_vehicle import MATCH_IOU, MIN_CONF, NMS_IOU, match_frames, predict, read_labels, score_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True, help="Primary evaluation JSON")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output path.")

    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    if settings["iou"] != MATCH_IOU or settings["nms_iou"] != NMS_IOU:
        parser.error("Matching and NMS thresholds must agree with the primary report.")
    args.imgsz = int(settings["imgsz"])
    args.batch = 2
    confidence = float(settings["D_val"]["confidence"])
    fps = 5.0

    with ZipFile(args.labels) as archive:
        names = [
            PurePosixPath(line.strip()).stem
            for line in archive.read("test.txt").decode("utf-8-sig").splitlines()
            if line.strip()
        ]
    if names != [f"far_frame_{i:05d}" for i in range(12)]:
        parser.error("Expected the 12 contiguous reviewed frames of the supplemental clip.")

    reference = read_labels(args.labels, "test", names)
    candidate = YOLO(args.weights)
    matches = match_frames(reference, predict(candidate, args.frames, names, args, MIN_CONF))
    metrics = score_result(matches, sum(map(len, reference.values())), confidence)
    metrics.update({"frames": len(names), "fps": fps, "observed_seconds": len(names) / fps})
    report = {
        "clip": "https://www.pexels.com/video/29464615/",
        "source_start_s": 4.8,
        "scope": "Only the 200–400 m band is scored in the submission for this supplemental clip.",
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "imgsz": args.imgsz,
        "iou": MATCH_IOU,
        "nms_iou": NMS_IOU,
        "confidence_selected_on_D": confidence,
        "eval_unbanded": metrics,
        "eval_predictions": {
            key: [box for box in frame if box["score"] >= confidence]
            for key, frame in matches.items()
        },
    }
    report["nominal_range_estimates"] = estimate(report, reference, 3840, 2160, 60, 4.5)
    report["fov_sensitivity"] = {
        str(fov): estimate(report, reference, 3840, 2160, fov, 4.5)["bands"]["200–400 m"]
        for fov in (55, 65)
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(json.dumps(report["nominal_range_estimates"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
