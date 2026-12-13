"""SIFT matching and multi-view track building."""
from __future__ import annotations

import cv2
import numpy as np


def detect_sift(image: np.ndarray, max_features: int = 8000):
    """SIFT keypoints (M, 2) float32 pixel coords and descriptors (M, 128)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    sift = cv2.SIFT_create(nfeatures=max_features)
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([k.pt for k in kps]), desc


def match_pair(kp1, desc1, kp2, desc2, ratio: float = 0.75,
               ransac_px: float = 2.0, min_inliers: int = 15) -> np.ndarray:
    """Lowe ratio test followed by fundamental-matrix RANSAC.

    Returns (K, 2) int array of keypoint index pairs (idx1, idx2).
    """
    empty = np.zeros((0, 2), dtype=np.int64)
    if len(desc1) < 2 or len(desc2) < 2:
        return empty
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc1, desc2, k=2)
    best = {}  # enforce one-to-one: keep the closest match per train index
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
                best[m.trainIdx] = m
    if len(best) < max(8, min_inliers):
        return empty
    idx = np.array([[m.queryIdx, m.trainIdx] for m in best.values()], dtype=np.int64)
    F, mask = cv2.findFundamentalMat(kp1[idx[:, 0]], kp2[idx[:, 1]],
                                     cv2.FM_RANSAC, ransac_px, 0.999)
    if F is None or mask is None:
        return empty
    idx = idx[mask.ravel().astype(bool)]
    return idx if len(idx) >= min_inliers else empty


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_tracks(pair_matches: dict, min_views: int = 3) -> list[list[tuple[int, int]]]:
    """Merge pairwise matches into tracks.

    pair_matches: {(i, j): (K, 2) array of keypoint index pairs}.
    A track is a sorted list of (image_idx, keypoint_idx). Tracks that
    contain two keypoints from the same image (inconsistent merges) or
    span fewer than ``min_views`` images are dropped.
    """
    uf = UnionFind()
    for (i, j), idx in pair_matches.items():
        for a, b in idx:
            uf.union((i, int(a)), (j, int(b)))
    groups = {}
    for node in list(uf.parent):
        groups.setdefault(uf.find(node), []).append(node)
    tracks = []
    for nodes in groups.values():
        images = [n[0] for n in nodes]
        if len(images) < min_views or len(set(images)) != len(images):
            continue
        tracks.append(sorted(nodes))
    tracks.sort()
    return tracks


def match_sequence(images, window: int = 5, ratio: float = 0.75,
                   ransac_px: float = 2.0, min_views: int = 3):
    """Match every frame with the next ``window`` frames and build tracks.

    Returns (keypoints per image, tracks, number of verified pairs).
    """
    feats = [detect_sift(im) for im in images]
    pair_matches = {}
    for i in range(len(images)):
        for j in range(i + 1, min(i + 1 + window, len(images))):
            idx = match_pair(feats[i][0], feats[i][1], feats[j][0], feats[j][1],
                             ratio=ratio, ransac_px=ransac_px)
            if len(idx):
                pair_matches[(i, j)] = idx
    tracks = build_tracks(pair_matches, min_views=min_views)
    return [f[0] for f in feats], tracks, len(pair_matches)
