# Vehicle detection on aerial traffic footage

The trained, single-class detector has **353,290 parameters**. It matched 1 of 65 reference boxes on the near clip and 7 of 12 on the supplemental far clip. Estimated range results use separate short samples and explicit camera assumptions.

## Data

The split is by clip. A–C train the detector, D selects the checkpoint and inference settings, and eval is held out. All labels use class 0, `vehicle`.

| Split | Frames | Video |
| --- | ---: | --- |
| Train A | 19 | [Highway interchange](https://www.pexels.com/video/8968356/) |
| Train B | 31 | [Rural highway](https://www.pexels.com/video/5382494/) |
| Train C | 17 | [Highway, aerial view](https://www.pexels.com/video/8457857/) |
| Val D | 24 | [Urban intersection](https://www.pexels.com/video/3405804/) |
| Eval near | 26 reviewed | [Daytime city highway](https://www.pexels.com/video/32179597/) |
| Eval far | 12 reviewed | [Highway through forest](https://www.pexels.com/video/29464615/) |

The near score uses frames 0–25 at 5 FPS (5.2 s). The independent far sample starts at nominal source time 4.8 s and contains 12 frames at 5 FPS (2.4 s).

## Labels

I started from `yolo11s.pt` proposals at `imgsz=960` with confidence 0.15. I mapped `car`, `motorcycle`, `bus`, and `truck` to `vehicle`. A coupled tractor–trailer counts as one vehicle. Detached trailers are out of scope.

| Export | Review scope | Boxes | Added / removed / adjusted |
| --- | --- | ---: | --- |
| `train_checked.zip` | Partial CVAT review of 67 frames | 843 | 244 / 18 / 24 |
| `val_checked.zip` | D frames 5 and 18 manually checked | 892 | 135 / 27 / 21 |
| `eval_checked.zip` | Near segment, frames 0–25 | 65 | Five reviewed tracks |
| `far_29464615_checked.zip` | Far segment, frames 0–11 | 48 | One in-band track plus three context tracks |

The edit counts are approximate one-to-one comparisons at IoU ≥ 0.50 against `labels_raw.zip`. A large box adjustment can count as a removal and an addition. For the far clip, AI-assisted visual review retained 48 boxes from 278 YOLO11s proposals across full-frame and cropped passes. Three outside-band tracks were retained for matching context. [Far label review](reports/far_29464615_review.json).

## Training

I trained `vehicle_tiny.yaml` from random initialization in Ultralytics 8.4.230. It uses 16, 32, and 64 channels with detection heads at strides 8 and 16. The YOLO11s proposal generator contains 9,458,752 parameters. The saved candidate contains **353,290** (353,274 trainable before fusion), below the 500,000 limit.

The CPU run completed 57 of 60 epochs in 15 min 7 s. Epoch 42 was selected by mAP50–95 on D (mAP50 **1.167%**, mAP50–95 **0.229%**, recall **9.753%**). The checkpoint was loaded and checked against the YAML. The log is in [reports/results.csv](reports/results.csv).

With Python 3.12 and the listed dependencies, put the training JPGs in `frames/A` through `frames/D` as `frame_00000.jpg`, etc. The data preparation script pairs them with the CVAT manifests.

```powershell
python -m pip install -r requirements.txt
python .\prepare_vehicle_dataset.py --output vehicle_dataset_checked
yolo detect train model=vehicle_tiny.yaml data=vehicle_dataset_checked/data.yaml imgsz=640 batch=4 epochs=60 patience=15 mosaic=0.5 scale=0.3 fliplr=0.5 close_mosaic=10 seed=0 pretrained=False workers=0 device=cpu project=runs/detect name=vehicle_tiny_640
```

## Eval setup

With fixed weights, I compared 640 and 960 on D. At 640, mAP50–95 was **0.227%**, versus **0.00821%** at 960. I selected **640** and then **confidence 0.025** by maximum F1 over a fixed grid on D (F1 **2.40%**). D has only two confirmed manually reviewed frames, so the comparison is provisional. I fixed the weights, resolution, and threshold before scoring either eval clip.

I match predictions in descending confidence order, one-to-one at IoU ≥ 0.50. Track delay starts on the first reviewed frame where the object is visible. I compute false alarms per minute as `FP × 60 / (N_frames / FPS)`. The separate row using the brief's literal `FP × 60 / N_frames` uses sample counts. With these 5 FPS clips the elapsed-time rate is five times larger.

For approximate range, I assume horizontal FOV **60°** and a **4.5 m** reference vehicle. For each source resolution, `f = width / (2 tan(FOV/2))` and `distance ≈ 4.5 × f / long_box_edge_px`. This is a size-based proxy. Actual FOV, vehicle length, pose, and clipping can shift individual estimates. At 60° the near references span approximately **18.6–72.8 m** and the far track **237.2–373.2 m**. The estimated 200–400 m band has 12 references at 60°, 10 at 55°, and 13 at 65° in the supplemental sample. The nominal far result covers one vehicle in a single scene.

Run the scoring and range estimate from the repository root. For the compact bundle, copy the locally exported `val_D_frames.zip` and `val_eval_frames.zip` into `data/`. The far JPEG archive is included. See [archive hashes and provenance](reports/provenance.md). The last command recreates the near comparison video using FFmpeg.

```powershell
python .\evaluate_vehicle.py --weights weights/best.pt --val-frames data/val_D_frames.zip --eval-frames data/val_eval_frames.zip --eval-fps 5 --imgsz 640
python .\estimate_eval_ranges.py --report vehicle_eval.json --labels eval_checked.zip --width 2160 --height 3840 --hfov 60 --reference-length 4.5 --output range_estimates.json
python .\evaluate_far_clip.py --weights weights/best.pt --settings vehicle_eval.json --frames data/far_29464615_frames.zip --labels far_29464615_checked.zip --output far_eval.json
python .\render_vehicle_eval.py --report vehicle_eval.json --frames data/val_eval_frames.zip --labels eval_checked.zip --output rendered_eval
```

## Results

| Metric | Estimated 0–200 m (near clip) | Estimated 200–400 m (far clip) |
| --- | ---: | ---: |
| Reference boxes / tracks | 65 / 5 | 12 / 1 |
| TP / FP / FN | 1 / 787 / 64 | 7 / 15 / 5 |
| Detection rate | 1.54% | 58.33% |
| Precision | 0.127% | 31.82% |
| False alarms per minute of video | 9,080.8 | 375.0 |
| Brief formula: FP × 60 / sampled frames | 1,816.15 | 75.0 |
| Time to first detection | 0.2 s for one detected track | 0.0 s from first reviewed frame |

Four of five near tracks never matched. The far track was already visible in the first sampled frame, where it matched. Its actual entry time is unknown. The sample lengths, scenes, and track composition differ across the two clips. The earlier YOLO11s proposals matched 12 of 65 boxes (18.46% recall, zero FP in the sample). Those proposals seeded manual review, which limits their use as an independent comparison.

The comparison shows misses and fragmented predictions around visible cars, along with false alarms on roadside features. Near frame 21 has the only near match. Blue denotes references, green true positives, and orange false positives. [Near examples](demo/eval_examples.jpg) · [Near video](demo/eval_preview.mp4) · [Far reference track](demo/far_reference_track.jpg) · [Far video](demo/far_preview.mp4) · [Far scores](reports/far_29464615_eval.json).

## What next

- Expand the single-track far sample with calibrated clips covering varied vehicle sizes and viewpoints.
- Finish reviewing D and increase the diversity of checked A–C frames before retuning. Keep the holdout separate from model decisions.

I used AI assistance to draft scripts, audit annotation exports, verify the architecture, and prepare this report.
