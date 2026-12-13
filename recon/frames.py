"""Frame selection from video: sharpest frame of each of N equal windows."""
from __future__ import annotations

import os

import cv2
import numpy as np


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian (higher = sharper)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def resize_max_side(image: np.ndarray, max_side: int = 1024) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def select_sharp_frames(video_path: str, num_frames: int = 24) -> list[int]:
    """Indices of the sharpest frame in each of ``num_frames`` equal windows."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    scores = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Score at a bounded resolution so the pass stays fast on 4K video.
        scores.append(sharpness(resize_max_side(frame, 640)))
    cap.release()
    total = len(scores)
    if total == 0:
        raise IOError(f"no frames decoded from: {video_path}")
    n = min(num_frames, total)
    edges = np.linspace(0, total, n + 1).round().astype(int)
    scores = np.asarray(scores)
    return [int(a + np.argmax(scores[a:b])) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def extract_frames(video_path: str, out_dir: str, num_frames: int = 24,
                   max_side: int = 1024, jpeg_quality: int = 95) -> list[str]:
    """Save the selected frames as ``frame_XXXX.jpg`` and return their paths."""
    wanted = select_sharp_frames(video_path, num_frames)
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    paths, idx, k = [], 0, 0
    while k < len(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if idx == wanted[k]:
            path = os.path.join(out_dir, f"frame_{k:04d}.jpg")
            cv2.imwrite(path, resize_max_side(frame, max_side),
                        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            paths.append(path)
            k += 1
        idx += 1
    cap.release()
    return paths
