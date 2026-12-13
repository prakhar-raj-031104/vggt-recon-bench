"""VGGT cameras -> SIFT tracks -> triangulation -> bundle adjustment."""
from __future__ import annotations

import time

import numpy as np

from .ba import bundle_adjust
from .geometry import project, projection_matrix, triangulate_robust
from .matching import match_sequence


def triangulate_tracks(R, t, K, keypoints, tracks, max_error: float = 4.0,
                       min_views: int = 3):
    """Triangulate tracks with known cameras.

    Observations with negative depth or reprojection error above
    ``max_error`` px are rejected; a track survives if at least
    ``min_views`` observations agree.

    Returns points (M, 3) and flat observation arrays cam_idx, pt_idx, xy.
    """
    Ps = np.stack([projection_matrix(R[i], t[i], K[i]) for i in range(len(R))])
    points, cam_idx, pt_idx, xy = [], [], [], []
    for track in tracks:
        imgs = np.array([im for im, _ in track])
        obs = np.array([keypoints[im][kp] for im, kp in track], dtype=np.float64)
        out = triangulate_robust(Ps[imgs], obs, max_error=max_error, min_views=min_views)
        if out is None:
            continue
        X, mask = out
        pid = len(points)
        points.append(X)
        cam_idx.extend(imgs[mask].tolist())
        pt_idx.extend([pid] * int(mask.sum()))
        xy.extend(obs[mask].tolist())
    return (np.reshape(points, (-1, 3)), np.asarray(cam_idx, dtype=np.int64),
            np.asarray(pt_idx, dtype=np.int64), np.reshape(xy, (-1, 2)))


def point_colors(images, cam_idx, pt_idx, xy, n_points: int) -> np.ndarray:
    """Mean RGB (uint8) of each point over its observations."""
    acc = np.zeros((n_points, 3))
    cnt = np.zeros(n_points)
    for c, p, (x, y) in zip(cam_idx, pt_idx, xy):
        im = images[c]
        h, w = im.shape[:2]
        px = im[min(max(int(round(y)), 0), h - 1), min(max(int(round(x)), 0), w - 1)]
        acc[p] += px if im.ndim == 3 else np.repeat(px, 3)
        cnt[p] += 1
    return (acc / np.maximum(cnt, 1)[:, None]).round().astype(np.uint8)


def per_point_errors(R, t, K, points, cam_idx, pt_idx, xy) -> np.ndarray:
    """Mean reprojection error (px) of each point."""
    err = np.zeros(len(points))
    cnt = np.zeros(len(points))
    for c in np.unique(cam_idx):
        sel = cam_idx == c
        e = np.linalg.norm(project(points[pt_idx[sel]], R[c], t[c], K[c]) - xy[sel], axis=1)
        np.add.at(err, pt_idx[sel], e)
        np.add.at(cnt, pt_idx[sel], 1)
    return err / np.maximum(cnt, 1)


def refine(extrinsic, intrinsic, images, run_ba: bool = True, window: int = 5,
           max_error: float = 4.0, min_points: int = 20) -> dict:
    """Refine VGGT cameras with classical geometry.

    extrinsic (N, 3, 4), intrinsic (N, 3, 3), images: N RGB uint8 arrays
    at the resolution the intrinsics refer to.

    Returns dict with R, t, points, colors, errors, the observation
    arrays (cam_idx, pt_idx, xy) and ``stats``.
    """
    extrinsic = np.asarray(extrinsic, dtype=np.float64)
    K = np.asarray(intrinsic, dtype=np.float64)
    R, t = extrinsic[:, :, :3].copy(), extrinsic[:, :, 3].copy()
    timings = {}

    start = time.perf_counter()
    keypoints, tracks, n_pairs = match_sequence(images, window=window)
    timings["matching_s"] = time.perf_counter() - start

    start = time.perf_counter()
    points, cam_idx, pt_idx, xy = triangulate_tracks(R, t, K, keypoints, tracks,
                                                     max_error=max_error)
    timings["triangulation_s"] = time.perf_counter() - start

    stats = {
        "num_images": len(R),
        "num_verified_pairs": n_pairs,
        "num_tracks": len(tracks),
        "num_points": int(len(points)),
        "num_observations": int(len(xy)),
        "rmse_before": None,
        "rmse_after": None,
        "ba_ran": False,
        "timings": timings,
    }
    if len(points):
        resid = np.concatenate([
            np.linalg.norm(project(points[pt_idx[cam_idx == c]], R[c], t[c], K[c])
                           - xy[cam_idx == c], axis=1)
            for c in np.unique(cam_idx)])
        stats["rmse_before"] = float(np.sqrt(np.mean(resid ** 2)))

    if run_ba and len(points) >= min_points:
        start = time.perf_counter()
        out = bundle_adjust(R, t, K, points, cam_idx, pt_idx, xy)
        timings["ba_s"] = time.perf_counter() - start
        R, t, points = out["R"], out["t"], out["points"]
        stats.update(rmse_before=out["rmse_before"], rmse_after=out["rmse_after"],
                     ba_ran=True, ba_nfev=out["nfev"])

    return {
        "R": R, "t": t, "K": K, "points": points,
        "colors": point_colors(images, cam_idx, pt_idx, xy, len(points)),
        "errors": per_point_errors(R, t, K, points, cam_idx, pt_idx, xy),
        "cam_idx": cam_idx, "pt_idx": pt_idx, "xy": xy,
        "stats": stats,
    }
