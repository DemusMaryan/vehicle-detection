import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path, PurePosixPath
import re
from zipfile import BadZipFile, ZipFile


FRAME = re.compile(r"(?:(A|B|C|D|eval)_)?frame_(\d+)$", re.IGNORECASE)
CLIPS = {"A", "B", "C", "D", "EVAL"}
MANIFESTS = {"train.txt", "val.txt", "valid.txt", "test.txt"}


def frame_id(name):
    path = PurePosixPath(name.replace("\\", "/"))
    match = FRAME.fullmatch(path.stem)
    if match is None:
        return None
    clip, number = match.groups()
    if clip is None:
        clip = next((part for part in reversed(path.parts[:-1]) if part.upper() in CLIPS), "")
    return (clip.upper(), int(number)) if clip else None


def parse_boxes(contents, name):
    boxes = []
    for row, line in enumerate(contents.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) not in (5, 6):
            raise ValueError(f"{name}:{row}: expected a YOLO box with an optional track ID")
        category = int(fields[0])
        x, y, w, h = map(float, fields[1:5])
        if not all(isfinite(value) for value in (x, y, w, h)) or min(w, h) <= 0:
            raise ValueError(f"{name}:{row}: invalid bounding box")
        boxes.append((category, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return boxes


def read_dataset(path):
    if path.is_dir():
        entries = [(file.relative_to(path).as_posix(), file.read_text(encoding="utf-8-sig"))
                   for file in path.rglob("*.txt")]
    else:
        with ZipFile(path) as archive:
            entries = [(entry.filename, archive.read(entry).decode("utf-8-sig"))
                       for entry in archive.infolist()
                       if not entry.is_dir() and entry.filename.lower().endswith(".txt")]

    labels = {}
    declared = set()
    for name, contents in entries:
        if PurePosixPath(name).name.lower() in MANIFESTS:
            for line in contents.splitlines():
                key = frame_id(line.strip())
                if key is not None:
                    declared.add(key)
        key = frame_id(name)
        if key is not None:
            if key in labels:
                raise ValueError(f"Duplicate label file for {key}: {name}")
            labels[key] = parse_boxes(contents, name)
    return labels, declared


def iou(a, b):
    _, ax1, ay1, ax2, ay2 = a
    _, bx1, by1, bx2, by2 = b
    common = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    return common / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - common)


def count_changes(raw, reviewed, threshold, tolerance):
    matches = []
    for i, old in enumerate(raw):
        for j, new in enumerate(reviewed):
            if old[0] == new[0]:
                score = iou(old, new)
                if score >= threshold:
                    matches.append((score, i, j))

    used_raw = set()
    used_reviewed = set()
    fixed = 0
    for _, i, j in sorted(matches, reverse=True):
        if i in used_raw or j in used_reviewed:
            continue
        used_raw.add(i)
        used_reviewed.add(j)
        if any(abs(a - b) > tolerance for a, b in zip(raw[i][1:], reviewed[j][1:])):
            fixed += 1
    return len(reviewed) - len(used_reviewed), len(raw) - len(used_raw), fixed


def main():
    parser = argparse.ArgumentParser(description="Approximate raw vs reviewed YOLO annotation diff.")
    parser.add_argument("raw", type=Path, help="Raw label directory or YOLO ZIP")
    parser.add_argument("reviewed", type=Path, help="Reviewed label directory or CVAT YOLO ZIP")
    parser.add_argument("--only", nargs="+", metavar="FRAME", help="Limit to reviewed names such as A_frame_00000")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--tolerance", type=float, default=0.0001)
    args = parser.parse_args()
    if not (0 < args.iou <= 1) or args.tolerance < 0:
        parser.error("Expected 0 < --iou <= 1 and --tolerance >= 0")

    try:
        raw, raw_declared = read_dataset(args.raw)
        reviewed, reviewed_declared = read_dataset(args.reviewed)
        reviewed_frames = set(reviewed) | reviewed_declared
        frames = reviewed_frames
        if args.only:
            frames = {frame_id(name) for name in args.only}
            if None in frames or frames - reviewed_frames:
                raise ValueError("--only contains invalid names or frames absent from the reviewed export")
        if not frames:
            raise ValueError("No comparable reviewed frames found")

        totals = defaultdict(lambda: [0, 0, 0, 0])
        for key in sorted(frames):
            if key not in raw and key not in raw_declared:
                raise ValueError(f"No raw label or raw manifest entry for {key[0]}_frame_{key[1]:05d}")
            added, removed, fixed = count_changes(raw.get(key, []), reviewed.get(key, []), args.iou, args.tolerance)
            row = totals[key[0]]
            row[0] += 1
            row[1] += added
            row[2] += removed
            row[3] += fixed
    except (OSError, ValueError, BadZipFile) as error:
        parser.error(str(error))

    print("clip,frames,added,removed,fixed")
    for clip, row in sorted(totals.items()):
        print(clip, *row, sep=",")
    print("TOTAL", *(sum(column) for column in zip(*totals.values())), sep=",")


if __name__ == "__main__":
    main()
