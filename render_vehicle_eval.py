"""Render the fixed evaluation predictions and reference annotations."""

import argparse
import json
import subprocess
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont, ImageOps

from evaluate_vehicle import read_labels


PORTRAIT_PANEL = (360, 640)
LANDSCAPE_PANEL = (640, 360)
HEADER_HEIGHT = 54
GT_COLOR = "#62d9ff"
TP_COLOR = "#7eed92"
FP_COLOR = "#ff795e"


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_boxes(panel, boxes, color, width):
    w, h = panel.size
    draw = ImageDraw.Draw(panel)
    for x1, y1, x2, y2 in boxes:
        draw.rectangle((x1 * w, y1 * h, x2 * w, y2 * h), outline=color, width=width)


def comparison(image, truth, predictions, index, fps):
    panel_size = LANDSCAPE_PANEL if image.width > image.height else PORTRAIT_PANEL
    panel = ImageOps.contain(image.convert("RGB"), panel_size, Image.Resampling.LANCZOS)
    reference = panel.copy()
    result = panel.copy()
    tp = [item["xyxyn"] for item in predictions if item["target"] is not None]
    fp = [item["xyxyn"] for item in predictions if item["target"] is None]
    draw_boxes(reference, [box for box, _ in truth], GT_COLOR, 2)
    draw_boxes(result, fp, FP_COLOR, 1)
    draw_boxes(result, tp, TP_COLOR, 3)

    width, height = panel_size
    canvas = Image.new("RGB", (2 * width, height + HEADER_HEIGHT), "#111923")
    canvas.paste(reference, ((width - panel.width) // 2, HEADER_HEIGHT))
    canvas.paste(result, (width + (width - panel.width) // 2, HEADER_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), f"Frame {index:02d}   ·   {index / fps:.1f} s", font=font(16), fill="white")
    draw.text((12, 31), f"Ground-truth boxes  ·  {len(truth)}", font=font(14), fill=GT_COLOR)
    draw.text((width + 12, 31), f"Predictions  ·  {len(tp)} TP  /  {len(fp)} FP",
              font=font(14), fill="white")
    draw.line((width, 26, width, height + HEADER_HEIGHT), fill="#516071")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    predictions = report["eval_predictions"]
    stems = sorted(predictions)
    if not stems:
        parser.error("The report must contain at least one evaluated frame.")
    fps = report["eval_unbanded"]["fps"]
    truth = read_labels(args.labels, "test", stems)
    chosen = {0, len(stems) - 1}
    first_match = next((i for i, stem in enumerate(stems)
                        if any(p["target"] is not None for p in predictions[stem])), len(stems) // 2)
    chosen.add(first_match)
    if len(chosen) < 3:
        chosen.add(len(stems) // 2)

    args.output.mkdir(parents=True)
    examples = []
    with TemporaryDirectory(prefix="vehicle-video-") as temp, ZipFile(args.frames) as archive:
        frame_files = {PurePosixPath(n).stem: n for n in archive.namelist() if n.lower().endswith(".jpg")}
        for i, stem in enumerate(stems):
            filename = frame_files.get(stem) or frame_files[stem.removeprefix("eval_")]
            frame_index = int(stem.rsplit("_", 1)[1])
            with Image.open(BytesIO(archive.read(filename))) as source:
                rendered = comparison(source, truth[stem], predictions[stem], frame_index, fps)
            rendered.save(Path(temp) / f"{i:05d}.png")
            if i in chosen:
                examples.append(rendered)
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-framerate", str(fps),
             "-i", str(Path(temp) / "%05d.png"), "-vf", "fps=30", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output / "eval_preview.mp4")],
            check=True,
        )

    w, h = examples[0].size
    contact = Image.new("RGB", (w * len(examples), h), "#111923")
    for i, rendered in enumerate(examples):
        contact.paste(rendered, (i * w, 0))
    contact.save(args.output / "eval_examples.jpg", quality=93)


if __name__ == "__main__":
    main()
