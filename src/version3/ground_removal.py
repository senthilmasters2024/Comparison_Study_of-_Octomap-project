"""
RANSAC ground plane removal — pure NumPy, no sklearn.

For each 3D LiDAR scan (already in odom frame):
  1. Sample from the lowest 30 % of points to fit a plane
  2. RANSAC: find the plane that has the most inliers within RANSAC_THRESH
  3. Return only points that are GROUND_MIN_ABOVE .. GROUND_MAX_ABOVE
     above the fitted plane

Why RANSAC instead of a fixed Z cut:
  - Indoor floors are not perfectly level; the robot tilts on uneven ground
  - A fixed cut at z=0.05 m may include floor noise or miss low obstacles
  - RANSAC adapts the ground model to each scan automatically
"""
from __future__ import annotations
import numpy as np
from .config import RANSAC_ITER, RANSAC_THRESH, GROUND_MIN_ABOVE, GROUND_MAX_ABOVE

_rng = np.random.default_rng(0)   # fixed seed → reproducible maps


def fit_ground_plane(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Fit a plane to the ground using RANSAC on the lowest 30 % of scan points.

    Returns (normal, d) where  normal · p + d = 0  for ground points,
    with normal[2] > 0 (pointing upward).
    """
    if len(pts) < 3:
        # fallback: horizontal plane at the lowest point
        z0 = float(pts[:, 2].min()) if len(pts) else 0.0
        return np.array([0.0, 0.0, 1.0]), -z0

    # Restrict sampling to the lowest 30 % — ground is at the bottom
    z_cutoff = float(np.percentile(pts[:, 2], 30))
    cands = pts[pts[:, 2] <= z_cutoff]
    if len(cands) < 3:
        cands = pts

    n            = len(cands)
    best_inliers = 0
    best_normal  = np.array([0.0, 0.0, 1.0])
    best_d       = float(-np.percentile(pts[:, 2], 5))

    for _ in range(RANSAC_ITER):
        idx = _rng.choice(n, 3, replace=False)
        p0, p1, p2 = cands[idx]
        v1 = p1 - p0
        v2 = p2 - p0
        normal = np.cross(v1, v2)
        nm = np.linalg.norm(normal)
        if nm < 1e-8:
            continue
        normal = normal / nm
        if normal[2] < 0:
            normal = -normal          # ensure upward-pointing
        d = float(-normal @ p0)
        dists = np.abs(cands @ normal + d)
        n_in = int((dists < RANSAC_THRESH).sum())
        if n_in > best_inliers:
            best_inliers = n_in
            best_normal  = normal
            best_d       = d

    return best_normal, best_d


def remove_ground(pts: np.ndarray) -> np.ndarray:
    """
    Remove ground-plane and ceiling points from a 3D scan.

    Returns obstacle-relevant points in the band
    [GROUND_MIN_ABOVE, GROUND_MAX_ABOVE] above the fitted ground plane.
    """
    if len(pts) < 10:
        return pts
    normal, d = fit_ground_plane(pts)
    height_above = pts @ normal + d   # positive = above the fitted plane
    return pts[(height_above > GROUND_MIN_ABOVE) & (height_above < GROUND_MAX_ABOVE)]
