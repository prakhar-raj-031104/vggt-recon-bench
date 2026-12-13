"""Read / write COLMAP text models (cameras.txt, images.txt, points3D.txt).

COLMAP stores world-to-camera poses (same as OpenCV) with quaternions in
(qw, qx, qy, qz) order.
"""
from __future__ import annotations

import os

import numpy as np


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0.

    Shepperd's method: branch on the largest of (trace, R00, R11, R22) so
    the divisor is never small, which keeps it stable near 180 degrees.
    """
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] >= R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def quat_to_rotmat(q) -> np.ndarray:
    """Quaternion (w, x, y, z) -> rotation matrix."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def write_model(out_dir: str, names, R, t, K, sizes, points=None, colors=None,
                errors=None, cam_idx=None, pt_idx=None, xy=None) -> None:
    """Write a COLMAP text model.

    names: N image file names; R (N, 3, 3), t (N, 3), K (N, 3, 3);
    sizes: N (width, height) pairs or a single pair.
    Optional sparse points (M, 3) with colours (M, 3) uint8, per-point
    errors (M,) and flat observations (cam_idx, pt_idx, xy), from which
    the 2D point lists and 3D point tracks are written. Image, camera and
    point IDs are 1-based.
    """
    os.makedirs(out_dir, exist_ok=True)
    n = len(names)
    sizes = np.broadcast_to(np.asarray(sizes), (n, 2))
    K = np.broadcast_to(np.asarray(K, dtype=np.float64), (n, 3, 3))
    points = np.zeros((0, 3)) if points is None else np.asarray(points)
    m = len(points)
    has_obs = m > 0 and cam_idx is not None and len(cam_idx) > 0

    # Per-image 2D point lists and per-point tracks.
    points2d = [[] for _ in range(n)]
    tracks = [[] for _ in range(m)]
    if has_obs:
        for c, p, (x, y) in zip(cam_idx, pt_idx, xy):
            tracks[p].append((int(c) + 1, len(points2d[c])))
            points2d[c].append((float(x), float(y), int(p) + 1))

    with open(os.path.join(out_dir, "cameras.txt"), "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {n}\n")
        for i in range(n):
            w, h = sizes[i]
            f.write(f"{i + 1} PINHOLE {int(w)} {int(h)} {K[i, 0, 0]:.10g} "
                    f"{K[i, 1, 1]:.10g} {K[i, 0, 2]:.10g} {K[i, 1, 2]:.10g}\n")

    with open(os.path.join(out_dir, "images.txt"), "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {n}\n")
        for i in range(n):
            q = rotmat_to_quat(R[i])
            vals = " ".join(f"{v:.17g}" for v in list(q) + list(t[i]))
            f.write(f"{i + 1} {vals} {i + 1} {names[i]}\n")
            f.write(" ".join(f"{x:.4f} {y:.4f} {pid}" for x, y, pid in points2d[i]) + "\n")

    with open(os.path.join(out_dir, "points3D.txt"), "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {m}\n")
        for p in range(m):
            rgb = (128, 128, 128) if colors is None else tuple(int(v) for v in colors[p])
            err = 0.0 if errors is None else float(errors[p])
            track = " ".join(f"{im} {idx}" for im, idx in tracks[p])
            xyz = " ".join(f"{v:.17g}" for v in points[p])
            f.write(f"{p + 1} {xyz} {rgb[0]} {rgb[1]} {rgb[2]} {err:.6g} {track}".rstrip() + "\n")


def read_images_txt(path: str) -> dict:
    """Read images.txt -> {name: {"R", "t", "image_id", "camera_id"}}."""
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f if not ln.startswith("#")]
    while lines and not lines[-1].strip():
        lines.pop()
    out = {}
    # Two lines per image; the second (2D points) may legitimately be empty.
    for header in lines[0::2]:
        parts = header.split()
        if len(parts) < 10:
            raise ValueError(f"malformed images.txt line: {header!r}")
        out[" ".join(parts[9:])] = {
            "image_id": int(parts[0]),
            "R": quat_to_rotmat([float(v) for v in parts[1:5]]),
            "t": np.array([float(v) for v in parts[5:8]]),
            "camera_id": int(parts[8]),
        }
    return out


def read_points3d_txt(path: str):
    """Read points3D.txt -> (xyz (M, 3), rgb (M, 3) uint8)."""
    xyz, rgb = [], []
    with open(path) as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            parts = ln.split()
            xyz.append([float(v) for v in parts[1:4]])
            rgb.append([int(v) for v in parts[4:7]])
    return np.reshape(xyz, (-1, 3)), np.reshape(rgb, (-1, 3)).astype(np.uint8)
