"""Camera pose metrics: Sim(3) alignment, ATE, relative pose errors, AUC."""
from __future__ import annotations

import numpy as np

from .geometry import camera_center


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity (s, R, t) with ``dst ~= s * R @ src + t``.

    Umeyama, "Least-squares estimation of transformation parameters
    between two point patterns", PAMI 1991.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = np.mean(np.sum(xs ** 2, axis=1))
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale and var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def ate(pred_centers: np.ndarray, gt_centers: np.ndarray) -> dict:
    """Absolute trajectory error after Sim(3) alignment of camera centres."""
    s, R, t = umeyama(pred_centers, gt_centers)
    aligned = s * np.asarray(pred_centers) @ R.T + t
    err = np.linalg.norm(aligned - gt_centers, axis=1)
    return {"ate_rmse": float(np.sqrt(np.mean(err ** 2))),
            "ate_median": float(np.median(err)),
            "scale": s}


def relative_pose_errors(R_pred, t_pred, R_gt, t_gt, ambiguity: bool = True):
    """Rotation and translation-direction errors (degrees) over all pairs i<j.

    Relative poses are invariant to the choice of world frame, and the
    translation *direction* is invariant to scale. With ``ambiguity`` the
    translation angle is folded to [0, 90] as in the VGGT evaluation code.
    """
    R_pred, t_pred = np.asarray(R_pred), np.asarray(t_pred)
    R_gt, t_gt = np.asarray(R_gt), np.asarray(t_gt)
    i, j = np.triu_indices(len(R_pred), k=1)

    def relative(R, t):
        R_rel = R[j] @ np.transpose(R[i], (0, 2, 1))
        t_rel = t[j] - np.einsum("nab,nb->na", R_rel, t[i])
        return R_rel, t_rel

    Rp, tp = relative(R_pred, t_pred)
    Rg, tg = relative(R_gt, t_gt)
    dR = Rp @ np.transpose(Rg, (0, 2, 1))
    cos_r = np.clip((np.trace(dR, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    r_err = np.degrees(np.arccos(cos_r))

    eps = 1e-12
    cos_t = np.sum(tp * tg, axis=1) / (
        np.linalg.norm(tp, axis=1) * np.linalg.norm(tg, axis=1) + eps)
    t_err = np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))
    if ambiguity:
        t_err = np.minimum(t_err, np.abs(180.0 - t_err))
    return r_err, t_err


def pose_auc(r_err: np.ndarray, t_err: np.ndarray, max_threshold: int = 30) -> float:
    """Area under the accuracy curve of max(rot, trans) error up to a threshold.

    Same formulation as the VGGT / PoseDiffusion evaluation: accuracy is
    accumulated over 1-degree bins and averaged.
    """
    max_err = np.maximum(r_err, t_err)
    if len(max_err) == 0:
        return float("nan")
    hist, _ = np.histogram(max_err, bins=np.arange(max_threshold + 1))
    return float(np.mean(np.cumsum(hist / len(max_err))))


def evaluate_poses(R_pred, t_pred, R_gt, t_gt, thresholds=(5, 15, 30)) -> dict:
    """ATE + relative pose errors + AUC for world-to-camera poses."""
    out = ate(camera_center(R_pred, t_pred), camera_center(R_gt, t_gt))
    r_err, t_err = relative_pose_errors(R_pred, t_pred, R_gt, t_gt)
    out["num_images"] = int(len(R_pred))
    out["rre_mean_deg"] = float(np.mean(r_err))
    out["rre_median_deg"] = float(np.median(r_err))
    out["rte_mean_deg"] = float(np.mean(t_err))
    out["rte_median_deg"] = float(np.median(t_err))
    for th in thresholds:
        out[f"auc@{th}"] = pose_auc(r_err, t_err, th)
    return out
