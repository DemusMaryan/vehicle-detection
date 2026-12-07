"""Pair extracted JPGs with reviewed CVAT exports for Ultralytics training."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
from shutil import copy2
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


SPLITS = {
    "train": ("train_checked.zip", {"A", "B", "C"}),
    "val": ("val_checked.zip", {"D"}),
}
FRAME_NAME = re.compile(r"([A-D])_(frame_\d+\.jpg)")


def prepare_split(split, archive_path, clips, staging):
    images_output = staging / "images" / split
    labels_output = staging / "labels" / split
    images_output.mkdir(parents=True)
    labels_output.mkdir(parents=True)

    seen = set()
    missing_labels = []
    with ZipFile(archive_path) as archive:
        try:
            manifest = archive.read(f"{split}.txt").decode("utf-8-sig")
        except KeyError as error:
            raise ValueError(f"{archive_path}: missing {split}.txt") from error

        label_prefix = f"labels/{split}/"
        labels = {
            PurePosixPath(name).name: name
            for name in archive.namelist()
            if name.startswith(label_prefix) and name.endswith(".txt")
        }
        if not labels:
            raise ValueError(f"{archive_path}: no label files under {label_prefix}")

        for line in manifest.splitlines():
            if not line.strip():
                continue
            filename = PurePosixPath(line.strip().replace("\\", "/")).name
            match = FRAME_NAME.fullmatch(filename)
            if match is None or match[1] not in clips:
                raise ValueError(f"{archive_path}: unexpected {split} frame {filename}")
            if filename in seen:
                raise ValueError(f"{archive_path}: repeated frame {filename}")
            seen.add(filename)

            clip, original_name = match.groups()
            frame = Path("frames") / clip / original_name
            if not frame.is_file():
                raise FileNotFoundError(f"Missing source frame: {frame}")
            copy2(frame, images_output / filename)

            label = Path(filename).with_suffix(".txt").name
            entry = labels.get(label)
            if entry is None:
                missing_labels.append(filename)
                (labels_output / label).touch()
            else:
                (labels_output / label).write_bytes(archive.read(entry))

        if not seen:
            raise ValueError(f"{archive_path}: empty {split} manifest")

    return len(seen), missing_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("vehicle_dataset"))
    args = parser.parse_args()
    destination = args.output.resolve()

    try:
        if destination.exists():
            raise FileExistsError(f"{destination} already exists. Choose a new --output directory.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        summaries = {}
        with TemporaryDirectory(prefix=".vehicle-", dir=destination.parent) as temp:
            staging = Path(temp) / "dataset"
            for split, (archive, clips) in SPLITS.items():
                summaries[split] = prepare_split(split, Path(archive), clips, staging)
            root = json.dumps(destination.as_posix(), ensure_ascii=False)
            (staging / "data.yaml").write_text(
                f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: vehicle\n",
                encoding="utf-8",
            )
            staging.rename(destination)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"Cannot prepare the dataset: {error}\n")

    for split, (count, missing_labels) in summaries.items():
        print(f"{split}: {count} frames")
        for filename in missing_labels:
            print(f"  Empty label for {filename} (omitted in the CVAT export)")
    print(f"Dataset configuration: {destination / 'data.yaml'}")


if __name__ == "__main__":
    main()
