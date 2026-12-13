"""VGGT-1B inference (cameras + depth) using the official API.

Requires ``pip install git+https://github.com/facebookresearch/vggt.git``.
torch / vggt are imported lazily so the rest of the package (and the
tests) work without them.
"""
from __future__ import annotations

import time

import numpy as np


def run_vggt(image_paths: list[str], device: str | None = None,
             model_name: str = "facebook/VGGT-1B") -> dict:
    """Run VGGT on a list of image paths.

    Returns a dict with
      extrinsic  (N, 3, 4) world-to-camera [R | t], OpenCV convention
                 (first camera is the world frame),
      intrinsic  (N, 3, 3) in pixels of the *preprocessed* images,
      depth      (N, H, W), depth_conf (N, H, W),
      images     (N, H, W, 3) uint8 RGB, the preprocessed images the
                 intrinsics refer to,
      inference_time  seconds (forward pass only, excludes model load).
    """
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device.startswith("cuda")
    if use_cuda:
        # bfloat16 on Ampere (compute capability 8) and newer, fp16 otherwise.
        major = torch.cuda.get_device_capability()[0]
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32

    model = VGGT.from_pretrained(model_name).to(device).eval()
    images = load_and_preprocess_images(image_paths).to(device)  # (N, 3, H, W) in [0, 1]

    if use_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        batch = images[None]  # add batch dimension
        with torch.autocast(device_type="cuda" if use_cuda else "cpu",
                            dtype=dtype, enabled=use_cuda):
            aggregated_tokens_list, ps_idx = model.aggregator(batch)
        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, batch.shape[-2:])
        depth, depth_conf = model.depth_head(aggregated_tokens_list, batch, ps_idx)
    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    rgb = (images.permute(0, 2, 3, 1).clamp(0, 1) * 255).round().to(torch.uint8)
    depth = depth[0].float().cpu().numpy()
    if depth.ndim == 4:  # (N, H, W, 1)
        depth = depth[..., 0]
    return {
        "extrinsic": extrinsic[0].float().cpu().numpy().astype(np.float64),
        "intrinsic": intrinsic[0].float().cpu().numpy().astype(np.float64),
        "depth": depth,
        "depth_conf": depth_conf[0].float().cpu().numpy(),
        "images": rgb.cpu().numpy(),
        "inference_time": elapsed,
    }
