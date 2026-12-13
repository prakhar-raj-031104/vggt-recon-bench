#!/usr/bin/env python
"""Compare predicted vs ground-truth COLMAP images.txt (matched by image name)."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from recon.colmap_io import read_images_txt  # noqa: E402
from recon.metrics import evaluate_poses  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", required=True, help="predicted images.txt")
    ap.add_argument("--gt", required=True, help="ground-truth images.txt")
    args = ap.parse_args()

    pred, gt = read_images_txt(args.pred), read_images_txt(args.gt)
    names = sorted(set(pred) & set(gt))
    if len(names) < 3:
        sys.exit(f"only {len(names)} images in common; need at least 3")
    out = evaluate_poses(
        np.stack([pred[n]["R"] for n in names]), np.stack([pred[n]["t"] for n in names]),
        np.stack([gt[n]["R"] for n in names]), np.stack([gt[n]["t"] for n in names]))
    out["num_pred"], out["num_gt"] = len(pred), len(gt)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
