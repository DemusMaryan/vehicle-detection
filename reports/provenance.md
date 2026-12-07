# Evaluation provenance

The training log in [results.csv](results.csv) shows the peak validation mAP50–95 at epoch 42. The README records the resolution comparison on D. The near [evaluation JSON](vehicle_eval.json) logs the D confidence sweep and selected threshold 0.025. The [far evaluation JSON](far_29464615_eval.json) records the same settings and the SHA-256 of the evaluated weights.

## Checkpoint and data fingerprints

| Artifact | SHA-256 |
| --- | --- |
| weights/best.pt | `ce2fade46a9e9d73246b4140ac575e1586b89ac79598a16119db40bdd64ced62` |
| data/val_D_frames.zip | `38ec3ea19c42a9c6fb2090e6c35359a6675b19350621634c683cf480507c2190` |
| data/val_eval_frames.zip | `5c17454fdca50f933ab9d3a8a4e2de70dc1f1b9f15495501b0e932728d502160` |
| Original Pexels far video | `e224bf216b3bf764276ca8d819ba68a56d075c4a9a8a0d5c653cc7270040b849` |

Far source [Pexels clip 29464615](https://www.pexels.com/video/29464615/) · [downloaded MP4](https://videos.pexels.com/video-files/29464615/12683661_3840_2160_30fps.mp4).

The supplemental sample has 12 frames at 5 FPS from nominal source time 4.8 s.

```text
ffmpeg -v error -ss 4.8 -i 29464615.mp4 -an -vf fps=5 -frames:v 12 -q:v 2 -start_number 0 far_frame_%05d.jpg
```

The [far review report](far_29464615_review.json) contains 278 raw proposals, including overlapping full-frame and crop passes, and the 48 retained boxes after AI-assisted visual review. The 278 proposals are not a deduplicated reference set.
