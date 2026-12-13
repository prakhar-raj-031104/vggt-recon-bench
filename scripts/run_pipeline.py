#!/usr/bin/env python
"""Video or image folder -> VGGT cameras -> SIFT tracks + BA -> COLMAP models."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from recon.colmap_io import write_model  # noqa: E402
from recon.frames import extract_frames  # noqa: E402
from recon.pipeline import refine  # noqa: E402

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="input video file")
    src.add_argument("--images", help="folder of input images")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--num-frames", type=int, default=24,
                    help="frames to extract from the video (default 24)")
    ap.add_argument("--no-ba", action="store_true", help="skip bundle adjustment")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    total_start = time.perf_counter()
    timings = {}

    if args.video:
        start = time.perf_counter()
        paths = extract_frames(args.video, os.path.join(args.out, "frames"), args.num_frames)
        timings["frame_extraction_s"] = time.perf_counter() - start
    else:
        paths = sorted(p for p in glob.glob(os.path.join(args.images, "*"))
                       if p.lower().endswith(IMAGE_EXTS))
    if len(paths) < 2:
        sys.exit("need at least 2 input images")

    from recon.vggt_infer import run_vggt
    pred = run_vggt(paths)
    timings["vggt_inference_s"] = pred["inference_time"]

    # images/ holds the VGGT-preprocessed frames: all intrinsics, keypoints
    # and both COLMAP models refer to these pixels.
    image_dir = os.path.join(args.out, "images")
    os.makedirs(image_dir, exist_ok=True)
    names = []
    for i, im in enumerate(pred["images"]):
        names.append(f"{i:04d}.jpg")
        cv2.imwrite(os.path.join(image_dir, names[-1]), cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 98])
    h, w = pred["images"][0].shape[:2]

    ext, K = pred["extrinsic"], pred["intrinsic"]
    write_model(os.path.join(args.out, "sparse_vggt"), names, ext[:, :, :3], ext[:, :, 3],
                K, (w, h))

    res = refine(ext, K, list(pred["images"]), run_ba=not args.no_ba)
    write_model(os.path.join(args.out, "sparse_ba"), names, res["R"], res["t"], K, (w, h),
                points=res["points"], colors=res["colors"], errors=res["errors"],
                cam_idx=res["cam_idx"], pt_idx=res["pt_idx"], xy=res["xy"])

    stats = res["stats"]
    timings.update(stats.pop("timings"))
    timings["total_s"] = time.perf_counter() - total_start
    report = {"source": args.video or args.images, "image_size": [w, h], **stats,
              "timings": timings}
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
