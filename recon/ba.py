"""Bundle adjustment with scipy.optimize.least_squares.

Optimises camera rotations (axis-angle), translations and 3D points.
Intrinsics are fixed, and the first camera is held fixed to remove the
rigid gauge freedom.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .geometry import rodrigues, rotmat_to_rvec


def rotate(points: np.ndarray, rvecs: np.ndarray) -> np.ndarray:
    """Vectorised Rodrigues rotation of points (M, 3) by rvecs (M, 3)."""
    theta = np.linalg.norm(rvecs, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(theta > 1e-12, rvecs / theta, 0.0)
    cos, sin = np.cos(theta), np.sin(theta)
    dot = np.sum(k * points, axis=1, keepdims=True)
    return cos * points + sin * np.cross(k, points) + (1.0 - cos) * dot * k


def _residuals(params, n_cams, n_pts, rvec0, t0, cam_idx, pt_idx, xy, fx, fy, cx, cy):
    free = n_cams - 1
    rvecs = np.vstack([rvec0, params[: 3 * free].reshape(free, 3)])
    ts = np.vstack([t0, params[3 * free: 6 * free].reshape(free, 3)])
    pts = params[6 * free:].reshape(n_pts, 3)
    Xc = rotate(pts[pt_idx], rvecs[cam_idx]) + ts[cam_idx]
    z = Xc[:, 2]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    res = np.empty((len(xy), 2))
    res[:, 0] = fx * Xc[:, 0] / z + cx - xy[:, 0]
    res[:, 1] = fy * Xc[:, 1] / z + cy - xy[:, 1]
    return res.ravel()


def _sparsity(n_cams, n_pts, cam_idx, pt_idx):
    free = n_cams - 1
    n_obs = len(cam_idx)
    A = lil_matrix((2 * n_obs, 6 * free + 3 * n_pts), dtype=int)
    obs = np.arange(n_obs)
    moving = cam_idx > 0
    o, c = obs[moving], cam_idx[moving] - 1
    for k in range(3):
        for row in (2 * o, 2 * o + 1):
            A[row, 3 * c + k] = 1                 # rotation
            A[row, 3 * free + 3 * c + k] = 1      # translation
        A[2 * obs, 6 * free + 3 * pt_idx + k] = 1
        A[2 * obs + 1, 6 * free + 3 * pt_idx + k] = 1
    return A


def _rmse(res: np.ndarray) -> float:
    """RMS of the per-observation reprojection distance in pixels."""
    return float(np.sqrt(np.mean(np.sum(res.reshape(-1, 2) ** 2, axis=1))))


def bundle_adjust(R, t, K, points, cam_idx, pt_idx, xy,
                  f_scale: float = 2.0, max_nfev: int = 100, verbose: int = 0) -> dict:
    """Refine cameras and points.

    R (N, 3, 3), t (N, 3), K (N, 3, 3) or (3, 3), points (M, 3);
    observation k sees point ``pt_idx[k]`` in camera ``cam_idx[k]`` at
    pixel ``xy[k]``.

    Returns dict with refined ``R``, ``t``, ``points`` and
    ``rmse_before`` / ``rmse_after`` (pixels), plus solver info.
    """
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    cam_idx = np.asarray(cam_idx, dtype=np.int64)
    pt_idx = np.asarray(pt_idx, dtype=np.int64)
    xy = np.asarray(xy, dtype=np.float64)
    n_cams, n_pts = len(R), len(points)
    K = np.broadcast_to(np.asarray(K, dtype=np.float64), (n_cams, 3, 3))
    fx, fy = K[cam_idx, 0, 0], K[cam_idx, 1, 1]
    cx, cy = K[cam_idx, 0, 2], K[cam_idx, 1, 2]

    rvecs = np.array([rotmat_to_rvec(Ri) for Ri in R])
    x0 = np.hstack([rvecs[1:].ravel(), t[1:].ravel(), points.ravel()])
    args = (n_cams, n_pts, rvecs[0], t[0], cam_idx, pt_idx, xy, fx, fy, cx, cy)

    rmse_before = _rmse(_residuals(x0, *args))
    sol = least_squares(
        _residuals, x0, args=args,
        jac_sparsity=_sparsity(n_cams, n_pts, cam_idx, pt_idx),
        method="trf", loss="huber", f_scale=f_scale, x_scale="jac",
        ftol=1e-8, xtol=1e-10, max_nfev=max_nfev, verbose=verbose,
    )
    free = n_cams - 1
    rvecs_new = np.vstack([rvecs[0], sol.x[: 3 * free].reshape(free, 3)])
    R_new = rodrigues(rvecs_new)
    R_new[0] = R[0]
    t_new = np.vstack([t[0], sol.x[3 * free: 6 * free].reshape(free, 3)])
    return {
        "R": R_new,
        "t": t_new,
        "points": sol.x[6 * free:].reshape(n_pts, 3),
        "rmse_before": rmse_before,
        "rmse_after": _rmse(sol.fun),
        "nfev": int(sol.nfev),
        "status": int(sol.status),
    }
