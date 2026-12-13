"""Core multi-view geometry helpers.

Conventions follow OpenCV / COLMAP: a camera is (R, t) with
``X_cam = R @ X_world + t`` and pixels ``x ~ K @ X_cam``.
"""
from __future__ import annotations

import itertools

import numpy as np


def rodrigues(rvec: np.ndarray) -> np.ndarray:
    """Axis-angle vector(s) (..., 3) -> rotation matrix/matrices (..., 3, 3)."""
    rvec = np.asarray(rvec, dtype=np.float64)
    theta = np.linalg.norm(rvec, axis=-1, keepdims=True)
    safe = np.where(theta < 1e-12, 1.0, theta)
    k = rvec / safe
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zero = np.zeros_like(kx)
    K = np.stack(
        [zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], axis=-1
    ).reshape(rvec.shape[:-1] + (3, 3))
    s = np.sin(theta)[..., None]
    c = np.cos(theta)[..., None]
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + s * K + (1.0 - c) * (K @ K)


def rotmat_to_rvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (3, 3) -> axis-angle vector (3,). Stable near 0 and pi."""
    R = np.asarray(R, dtype=np.float64)
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-8:
        return 0.5 * w
    if np.pi - theta < 1e-5:
        # Near pi the antisymmetric part vanishes: use the symmetric part.
        A = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(A)))
        axis = A[:, i] / np.sqrt(max(A[i, i], 1e-16))
        if np.dot(axis, w) < 0:
            axis = -axis
        return theta * axis / np.linalg.norm(axis)
    return theta * w / (2.0 * np.sin(theta))


def rotation_angle_deg(R: np.ndarray) -> np.ndarray:
    """Rotation angle in degrees of matrix/matrices (..., 3, 3)."""
    tr = np.trace(R, axis1=-2, axis2=-1)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def depth_in_camera(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Z coordinate of world points (N, 3) in the camera frame."""
    points = np.atleast_2d(points)
    return points @ R[2] + t[2]


def project(points: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project world points (N, 3) to pixels (N, 2)."""
    points = np.atleast_2d(points)
    Xc = points @ R.T + t
    uv = Xc @ K.T
    return uv[:, :2] / uv[:, 2:3]


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Camera centre(s) in world coordinates, C = -R^T t. Supports batches."""
    R = np.asarray(R)
    t = np.asarray(t)
    return -np.einsum("...ji,...j->...i", R, t)


def projection_matrix(R: np.ndarray, t: np.ndarray, K: np.ndarray) -> np.ndarray:
    """3x4 projection matrix P = K [R | t]."""
    return K @ np.hstack([R, np.reshape(t, (3, 1))])


def triangulate_dlt(Ps, xs) -> np.ndarray:
    """Linear (DLT) triangulation of one point from >= 2 views.

    Ps: (V, 3, 4) projection matrices, xs: (V, 2) pixel observations.
    """
    Ps = np.asarray(Ps, dtype=np.float64)
    xs = np.asarray(xs, dtype=np.float64)
    A = np.empty((2 * len(Ps), 4))
    A[0::2] = xs[:, 0:1] * Ps[:, 2] - Ps[:, 0]
    A[1::2] = xs[:, 1:2] * Ps[:, 2] - Ps[:, 1]
    # Row-normalise for conditioning.
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-18
    X = np.linalg.svd(A)[2][-1]
    if abs(X[3]) < 1e-14:
        return np.full(3, np.nan)
    return X[:3] / X[3]


def reprojection_errors(X: np.ndarray, Ps: np.ndarray, xs: np.ndarray):
    """Per-view pixel error and depth of point X under projection matrices Ps.

    Depth is in units of the third row of P, i.e. metric when P = K[R|t]
    with K[2] = (0, 0, 1).
    """
    Xh = np.append(X, 1.0)
    proj = np.asarray(Ps) @ Xh
    depth = proj[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = proj[:, :2] / depth[:, None]
    err = np.linalg.norm(uv - np.asarray(xs), axis=1)
    return err, depth


def triangulate_robust(Ps, xs, max_error: float = 4.0, min_views: int = 2, max_pairs: int = 60):
    """Triangulate a track, tolerating outlier observations.

    First tries DLT on all views. If some view has negative depth or
    reprojection error above ``max_error`` px, falls back to a small
    RANSAC over view pairs and re-triangulates from the largest inlier set.

    Returns ``(X, inlier_mask)`` or ``None`` if fewer than ``min_views``
    views agree.
    """
    Ps = np.asarray(Ps, dtype=np.float64)
    xs = np.asarray(xs, dtype=np.float64)
    n = len(Ps)
    if n < max(2, min_views):
        return None

    def inliers_of(X):
        if not np.all(np.isfinite(X)):
            return np.zeros(n, dtype=bool)
        err, depth = reprojection_errors(X, Ps, xs)
        return (depth > 0) & (err <= max_error)

    X = triangulate_dlt(Ps, xs)
    mask = inliers_of(X)
    if mask.all():
        return X, mask

    pairs = list(itertools.combinations(range(n), 2))
    if len(pairs) > max_pairs:
        step = len(pairs) / max_pairs
        pairs = [pairs[int(i * step)] for i in range(max_pairs)]
    best = np.zeros(n, dtype=bool)
    for i, j in pairs:
        m = inliers_of(triangulate_dlt(Ps[[i, j]], xs[[i, j]]))
        if m.sum() > best.sum():
            best = m
    if best.sum() < max(2, min_views):
        return None
    X = triangulate_dlt(Ps[best], xs[best])
    mask = inliers_of(X)
    if mask.sum() < max(2, min_views):
        return None
    return X, mask
