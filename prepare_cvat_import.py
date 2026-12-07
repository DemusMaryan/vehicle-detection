from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


SUBSETS = {"train": ("A", "B", "C"), "val": ("D",), "test": ("eval",)}


def main():
    inputs = {}
    for subset, clips in SUBSETS.items():
        entries = []
        for clip in clips:
            frames = sorted((Path("frames") / clip).glob("frame_*.jpg"))
            if not frames:
                raise SystemExit(f"No JPEG frames in frames/{clip}.")

            for frame in frames:
                label = Path("labels_raw") / clip / f"{frame.stem}.txt"
                if not label.is_file():
                    raise SystemExit(f"Missing raw annotation: {label}")
                entries.append((clip, frame, label))
        inputs[subset] = entries

    destination = Path("cvat_vehicle_review.zip").resolve()
    dataset_yaml = "path: ./\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: vehicle\n"

    with TemporaryDirectory(dir=destination.parent) as temporary_directory:
        temporary_archive = Path(temporary_directory) / destination.name
        with ZipFile(temporary_archive, mode="w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("data.yaml", dataset_yaml)
            for subset, entries in inputs.items():
                image_paths = []
                for clip, frame, label in entries:
                    stem = f"{clip}_{frame.stem}"
                    image_path = f"images/{subset}/{stem}.jpg"
                    archive.write(frame, image_path, compress_type=ZIP_STORED)
                    archive.write(label, f"labels/{subset}/{stem}.txt")
                    image_paths.append(image_path)
                archive.writestr(f"{subset}.txt", "\n".join(image_paths) + "\n")

        temporary_archive.replace(destination)

    for subset, entries in inputs.items():
        print(f"{subset}: {len(entries)} frames")
    print(f"Created {destination.name} ({destination.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
