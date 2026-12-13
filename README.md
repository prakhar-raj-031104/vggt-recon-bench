# vggt-recon-bench

Pose-free 3D reconstruction from phone video: **VGGT** (a feed-forward 3D
foundation model, CVPR 2025) refined with **classical geometry** (SIFT tracks +
bundle adjustment), benchmarked against **COLMAP**.

> **Status: work-in-progress prototype; benchmark numbers will be added as runs
> finish.** The geometry, bundle adjustment, metrics and COLMAP I/O are covered
> by synthetic-scene tests. No results on real data are reported yet.

## What it does

VGGT predicts cameras and depth for a set of images in a single forward pass,
with no SfM. Its poses are good but not pixel-accurate. This project asks how
much a cheap classical refinement closes the gap to COLMAP:

1. pick sharp frames from a phone video,
2. get cameras from VGGT-1B,
3. build multi-view SIFT tracks and triangulate them with the VGGT cameras,
4. run bundle adjustment (cameras + points, intrinsics fixed),
5. export COLMAP-format models that a 3D Gaussian Splatting trainer can use,
6. score the poses against a reference with ATE and pose AUC.

## Pipeline

```
 phone video
     │  frames.py: N equal windows, sharpest frame of each (variance of Laplacian)
     ▼
 N frames ──► vggt_infer.py: VGGT-1B ──► extrinsics, intrinsics, depth ──► sparse_vggt/
     │                                        │
     │  matching.py: SIFT + ratio test        │
     │  + F-matrix RANSAC, union-find tracks  │
     ▼                                        ▼
 multi-view tracks ──► pipeline.py: DLT triangulation with VGGT cameras
                            │   (drop negative depth / reprojection error > 4 px)
                            ▼
                       ba.py: bundle adjustment (Huber, sparse Jacobian)
                            │
                            ▼
                       sparse_ba/  (COLMAP text model: cameras, images, points3D)
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
     eval_poses.py: ATE, AUC       3DGS trainer (gsplat)
```

## Modules

| File | Purpose |
| --- | --- |
| `recon/geometry.py` | OpenCV-convention helpers (`X_cam = R X_world + t`): Rodrigues, projection, camera centre, DLT triangulation, robust triangulation |
| `recon/frames.py` | Frame extraction: sharpest frame per window, resized to max side 1024, saved as JPG |
| `recon/vggt_infer.py` | VGGT-1B inference through the official API (bf16 on Ampere+, fp16 otherwise) |
| `recon/matching.py` | SIFT, Lowe ratio test (0.75), fundamental-matrix RANSAC (2 px), union-find track building |
| `recon/ba.py` | Bundle adjustment with `scipy.optimize.least_squares` (TRF, Huber loss, sparse Jacobian, first camera fixed) |
| `recon/pipeline.py` | Triangulate tracks with VGGT cameras, run BA, colour the points, collect stats |
| `recon/metrics.py` | Umeyama Sim(3) alignment, ATE, relative rotation / translation-direction error, pose AUC@5/15/30 |
| `recon/colmap_io.py` | Write COLMAP text models, read `images.txt`, quaternion conversions |
| `scripts/run_pipeline.py` | CLI: video or images → `images/`, `sparse_vggt/`, `sparse_ba/`, `report.json` |
| `scripts/eval_poses.py` | CLI: predicted vs ground-truth `images.txt` → ATE + AUC as JSON |
| `tests/test_recon.py` | Synthetic-scene tests |

## Quick start

VGGT-1B needs a GPU; a free Colab or Kaggle GPU runtime works.

```bash
git clone https://github.com/prakhar-raj-031104/vggt-recon-bench.git
cd vggt-recon-bench
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/vggt.git
```

Run on a video (24 frames by default) or on a folder of images:

```bash
python scripts/run_pipeline.py --video my_scene.mp4 --out runs/my_scene
python scripts/run_pipeline.py --images path/to/images --out runs/my_scene
```

Add `--no-ba` to skip bundle adjustment. Outputs in `--out`:

| Path | Content |
| --- | --- |
| `frames/` | frames extracted from the video (only with `--video`) |
| `images/` | the frames as preprocessed by VGGT (width 518); all cameras below refer to these |
| `sparse_vggt/` | COLMAP text model with the raw VGGT cameras (no points) |
| `sparse_ba/` | COLMAP text model after bundle adjustment, with coloured sparse points and tracks |
| `report.json` | track / observation counts, reprojection RMSE before and after BA, timings |

The tests need only numpy, scipy, opencv and pytest (no torch, no VGGT):

```bash
pytest -q
```

## Evaluating poses

Build a reference reconstruction with COLMAP on the same `images/` folder and
export it as text (`colmap model_converter --output_type TXT`). Then:

```bash
python scripts/eval_poses.py --pred runs/my_scene/sparse_vggt/images.txt --gt colmap/sparse/0/images.txt
python scripts/eval_poses.py --pred runs/my_scene/sparse_ba/images.txt   --gt colmap/sparse/0/images.txt
```

Images are matched by file name. The output is JSON with:

- **ATE** (RMSE and median) of camera centres after Sim(3) Umeyama alignment,
  in the units of the reference,
- mean / median pairwise **relative rotation error** and
  **translation-direction error** in degrees,
- **AUC@5 / 15 / 30** of `max(rotation error, translation error)` over all
  image pairs, as in the VGGT paper.

## Training 3D Gaussian Splatting on `sparse_ba`

`sparse_ba/` is a standard COLMAP text model, so it drops into the layout the
[gsplat](https://github.com/nerfstudio-project/gsplat) example trainer expects:

```bash
mkdir -p data/my_scene/sparse/0
cp -r runs/my_scene/images data/my_scene/images
colmap model_converter --input_path runs/my_scene/sparse_ba \
    --output_path data/my_scene/sparse/0 --output_type BIN

git clone https://github.com/nerfstudio-project/gsplat.git
cd gsplat/examples && pip install -r requirements.txt
python simple_trainer.py default --data_dir ../../data/my_scene --data_factor 1 \
    --result_dir ../../runs/my_scene/gsplat
```

The model conversion to binary is only needed if the trainer's loader does not
read text models. The cameras are `PINHOLE`, one per image, so no undistortion
step is required.

## Benchmark plan

Each method will be run on the same frames; COLMAP is the pose reference, so
its ATE and AUC cells do not apply. Cells are empty until the runs finish.

| Method | ATE ↓ | AUC@30 ↑ | Reprojection RMSE (px) ↓ | 3DGS PSNR ↑ | Time (s) ↓ |
| --- | --- | --- | --- | --- | --- |
| COLMAP | | | | | |
| VGGT | | | | | |
| VGGT + BA | | | | | |

## Limitations

- Cameras and points live at VGGT's preprocessed resolution (width 518), so
  3DGS currently trains on those images, not on the full-resolution frames.
- Intrinsics are taken from VGGT and kept fixed in bundle adjustment; lens
  distortion is not modelled.
- Matching is sequential (each frame with the next 5), so there is no loop
  closure.

## Credits

Built on **VGGT: Visual Geometry Grounded Transformer** by Jianyuan Wang,
Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht and David
Novotny (CVPR 2025) — <https://github.com/facebookresearch/vggt>. The VGGT code
and weights have their own licence; check it before any commercial use.

```bibtex
@inproceedings{wang2025vggt,
  title     = {VGGT: Visual Geometry Grounded Transformer},
  author    = {Wang, Jianyuan and Chen, Minghao and Karaev, Nikita and Vedaldi, Andrea and Rupprecht, Christian and Novotny, David},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2025}
}
```

## License

MIT, see [LICENSE](LICENSE).
