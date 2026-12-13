import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recon import colmap_io, frames, geometry, matching, metrics  # noqa: E402
from recon.ba import bundle_adjust  # noqa: E402
from recon.pipeline import triangulate_tracks  # noqa: E402

K0 = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def look_at(center, target=np.zeros(3), up=np.array([0.0, -1.0, 0.0])):
    """World-to-camera (R, t) for a camera at `center` looking at `target`."""
    z = target - center
    z /= np.linalg.norm(z)
    x = np.cross(-up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ center


def make_scene(n_cams=8, n_pts=150, noise_px=0.2, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, (n_pts, 3))
    R, t = [], []
    for a in np.linspace(-0.6, 0.6, n_cams):
        c = np.array([5 * np.sin(a), 0.4 * np.cos(3 * a), -5 * np.cos(a)])
        Ri, ti = look_at(c)
        R.append(Ri)
        t.append(ti)
    R, t = np.array(R), np.array(t)
    cam_idx = np.repeat(np.arange(n_cams), n_pts)
    pt_idx = np.tile(np.arange(n_pts), n_cams)
    xy = np.concatenate([geometry.project(pts, R[i], t[i], K0) for i in range(n_cams)])
    xy += rng.normal(0, noise_px, xy.shape)
    return R, t, pts, cam_idx, pt_idx, xy, rng


def random_rotation(rng, max_deg=180.0):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    return geometry.rodrigues(axis * np.radians(rng.uniform(0, max_deg)))


def test_rodrigues_roundtrip_and_projection():
    rng = np.random.default_rng(1)
    for angle in [0.0, 1e-9, 0.3, 2.0, np.pi - 1e-7, np.pi]:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R = geometry.rodrigues(axis * angle)
        assert np.allclose(R, cv2.Rodrigues(axis * angle)[0], atol=1e-9)
        assert np.allclose(geometry.rodrigues(geometry.rotmat_to_rvec(R)), R, atol=1e-6)
    R, t = look_at(np.array([1.0, 2.0, -4.0]))
    assert np.allclose(geometry.camera_center(R, t), [1, 2, -4])
    assert np.allclose(geometry.project(np.zeros((1, 3)), R, t, K0), [[320, 240]])
    assert geometry.depth_in_camera(np.zeros((1, 3)), R, t)[0] > 0


def test_ba_recovers_perturbed_cameras():
    R, t, pts, cam_idx, pt_idx, xy, rng = make_scene()
    n = len(R)
    R_bad, t_bad = R.copy(), t.copy()
    for i in range(1, n):  # camera 0 is the gauge and stays put
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R_bad[i] = geometry.rodrigues(axis * np.radians(2.0)) @ R[i]
        d = rng.normal(size=3)
        t_bad[i] = t[i] + 0.1 * d / np.linalg.norm(d)
    # Initial structure from the perturbed cameras, as in the real pipeline.
    Ps = np.stack([geometry.projection_matrix(R_bad[i], t_bad[i], K0) for i in range(n)])
    pts0 = np.array([geometry.triangulate_dlt(Ps, xy[pt_idx == p]) for p in range(len(pts))])

    out = bundle_adjust(R_bad, t_bad, K0, pts0, cam_idx, pt_idx, xy)
    gt_c = geometry.camera_center(R, t)
    ate_before = metrics.ate(geometry.camera_center(R_bad, t_bad), gt_c)["ate_rmse"]
    ate_after = metrics.ate(geometry.camera_center(out["R"], out["t"]), gt_c)["ate_rmse"]

    assert out["rmse_before"] > 5.0
    assert out["rmse_after"] < 0.5
    assert ate_after * 5 <= ate_before
    assert np.allclose(out["R"][0], R_bad[0]) and np.allclose(out["t"][0], t_bad[0])


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(2)
    src = rng.normal(size=(30, 3))
    R_true, s_true, t_true = random_rotation(rng), 2.7, np.array([1.0, -2.0, 0.5])
    dst = s_true * src @ R_true.T + t_true
    s, R, t = metrics.umeyama(src, dst)
    assert np.isclose(s, s_true)
    assert np.allclose(R, R_true, atol=1e-9)
    assert np.allclose(t, t_true, atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)


def test_metrics_invariant_to_frame_and_scale():
    R, t, *_ = make_scene()
    rng = np.random.default_rng(3)
    # Same trajectory in another world frame: X_w = s * Q @ X_w' + d.
    Q, s, d = random_rotation(rng), 3.5, np.array([4.0, -1.0, 2.0])
    R2 = R @ Q
    t2 = (t + R @ d) / s
    out = metrics.evaluate_poses(R2, t2, R, t)
    assert out["ate_rmse"] < 1e-8 and out["ate_median"] < 1e-8
    assert out["rre_mean_deg"] < 1e-4 and out["rte_mean_deg"] < 1e-4
    assert out["auc@5"] == pytest.approx(1.0)
    assert out["auc@30"] == pytest.approx(1.0)
    # And a genuinely wrong trajectory scores worse.
    R3 = np.array([random_rotation(rng, 40) @ Ri for Ri in R])
    assert metrics.evaluate_poses(R3, t, R, t)["auc@30"] < 0.9


def test_triangulation_rejects_corrupted_observation():
    R, t, pts, *_ = make_scene(noise_px=0.0)
    n = len(R)
    Ps = np.stack([geometry.projection_matrix(R[i], t[i], K0) for i in range(n)])
    X_true = pts[0]
    xs = np.array([geometry.project(X_true[None], R[i], t[i], K0)[0] for i in range(n)])
    assert np.allclose(geometry.triangulate_dlt(Ps, xs), X_true, atol=1e-8)

    xs[3] += [60.0, -45.0]
    X, mask = geometry.triangulate_robust(Ps, xs, max_error=4.0, min_views=3)
    assert mask.sum() == n - 1 and not mask[3]
    assert np.allclose(X, X_true, atol=1e-6)

    # Through the pipeline entry point: the bad observation is dropped.
    keypoints = [xs[i][None] for i in range(n)]
    tracks = [[(i, 0) for i in range(n)]]
    P, cam_idx, pt_idx, xy = triangulate_tracks(R, t, np.stack([K0] * n), keypoints, tracks)
    assert len(P) == 1 and 3 not in cam_idx and len(cam_idx) == n - 1
    # A point behind the cameras is rejected outright.
    assert geometry.triangulate_robust(Ps[:2], xs[:2] * 0 + [[320, 240], [900, 240]]) is None


def test_quaternion_stable_near_180():
    rng = np.random.default_rng(4)
    for angle in [0.0, 1e-8, 1.0, np.pi - 1e-9, np.pi]:
        for _ in range(20):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            R = geometry.rodrigues(axis * angle)
            q = colmap_io.rotmat_to_quat(R)
            assert np.isclose(np.linalg.norm(q), 1.0)
            assert np.allclose(colmap_io.quat_to_rotmat(q), R, atol=1e-9)


def test_colmap_roundtrip(tmp_path):
    R, t, pts, cam_idx, pt_idx, xy, rng = make_scene(n_cams=5, n_pts=20)
    names = [f"img {i}.jpg" if i == 2 else f"img_{i}.jpg" for i in range(5)]
    colors = rng.integers(0, 255, (20, 3)).astype(np.uint8)
    colmap_io.write_model(str(tmp_path / "full"), names, R, t, K0, (640, 480), points=pts,
                          colors=colors, cam_idx=cam_idx, pt_idx=pt_idx, xy=xy)
    colmap_io.write_model(str(tmp_path / "poses_only"), names, R, t, K0, (640, 480))
    for sub in ("full", "poses_only"):
        back = colmap_io.read_images_txt(str(tmp_path / sub / "images.txt"))
        assert list(back) == names
        for i, name in enumerate(names):
            assert np.allclose(back[name]["R"], R[i], atol=1e-12)
            assert np.allclose(back[name]["t"], t[i], atol=1e-12)
            assert back[name]["image_id"] == i + 1
    xyz, rgb = colmap_io.read_points3d_txt(str(tmp_path / "full" / "points3D.txt"))
    assert np.allclose(xyz, pts) and np.array_equal(rgb, colors)
    cams = [ln.split() for ln in open(tmp_path / "full" / "cameras.txt") if ln[0] != "#"]
    assert len(cams) == 5 and cams[0][1:4] == ["PINHOLE", "640", "480"]
    # Each track entry (IMAGE_ID, POINT2D_IDX) points back at this 3D point.
    img_lines = [ln.rstrip("\n") for ln in open(tmp_path / "full" / "images.txt")
                 if ln[0] != "#"]
    p3d = [ln.split() for ln in open(tmp_path / "full" / "points3D.txt") if ln[0] != "#"]
    track = p3d[7][8:]
    assert len(track) == 2 * 5
    for im, idx in zip(map(int, track[0::2]), map(int, track[1::2])):
        pts2d = img_lines[2 * (im - 1) + 1].split()
        assert int(pts2d[3 * idx + 2]) == int(p3d[7][0])


def random_texture(rng, h=480, w=640):
    img = np.zeros((h, w), np.float32)
    for cell in (4, 8, 16, 32):
        small = rng.uniform(0, 1, (h // cell + 1, w // cell + 1)).astype(np.float32)
        img += cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def test_sift_matching_recovers_homography():
    rng = np.random.default_rng(5)
    img1 = random_texture(rng)
    a = np.radians(8)
    H_true = np.array([[1.05 * np.cos(a), -np.sin(a), 40.0],
                       [np.sin(a), 1.05 * np.cos(a), -25.0],
                       [1e-4, -5e-5, 1.0]])
    img2 = cv2.warpPerspective(img1, H_true, (640, 480))
    kp1, d1 = matching.detect_sift(img1)
    kp2, d2 = matching.detect_sift(img2)
    idx = matching.match_pair(kp1, d1, kp2, d2)
    assert len(idx) >= 50
    assert len(np.unique(idx[:, 1])) == len(idx)
    H, _ = cv2.findHomography(kp1[idx[:, 0]], kp2[idx[:, 1]], cv2.RANSAC, 2.0)
    corners = np.float32([[50, 50], [590, 50], [590, 430], [50, 430]]).reshape(-1, 1, 2)
    err = np.linalg.norm(cv2.perspectiveTransform(corners, H)
                         - cv2.perspectiveTransform(corners, H_true), axis=2)
    assert err.max() < 2.0


def test_build_tracks_union_find():
    pairs = {
        (0, 1): np.array([[0, 0], [1, 1], [2, 2]]),
        (1, 2): np.array([[0, 0], [1, 1]]),
        (0, 2): np.array([[1, 5]]),          # conflicts: image 2 gets kp 1 and kp 5
        (2, 3): np.array([[0, 0]]),
    }
    tracks = matching.build_tracks(pairs, min_views=3)
    assert tracks == [[(0, 0), (1, 0), (2, 0), (3, 0)]]  # 2-view and conflicting dropped


def test_frame_extraction_prefers_sharp_frames(tmp_path):
    rng = np.random.default_rng(6)
    n_windows, per_window = 4, 10
    sharp_at = [3, 17, 20, 39]
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    assert writer.isOpened()
    for i in range(n_windows * per_window):
        frame = cv2.cvtColor(random_texture(rng, 240, 320), cv2.COLOR_GRAY2BGR)
        if i not in sharp_at:
            frame = cv2.GaussianBlur(frame, (0, 0), 4.0)
        writer.write(frame)
    writer.release()

    assert frames.select_sharp_frames(path, n_windows) == sharp_at
    paths = frames.extract_frames(path, str(tmp_path / "out"), n_windows, max_side=160)
    assert len(paths) == n_windows
    for p in paths:
        img = cv2.imread(p)
        assert p.endswith(".jpg") and img is not None and max(img.shape[:2]) == 160
