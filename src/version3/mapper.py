"""
Version-3 mapper — pure 2D occupancy grid with:
  * RANSAC ground-plane removal  (ground_removal.py)
  * 2-D DDA ray casting          (same vectorised approach as v1)
  * Coarse-then-fine scan matching (from scan MATCH_START_SCAN onwards)

Design notes
------------
* The grid is a simple float32 numpy array (ny × nx).  No hash table or
  sliding window is needed: a 2D grid covering a typical indoor scene
  (≤50 m × 50 m at 5 cm cells) fits in ~20 MB.
* Scan matching searches over (dx, dy, dtheta) by scoring how many
  projected scan points land on currently-occupied cells, then applies
  the best correction before updating the map.
"""
from __future__ import annotations

import numpy as np

from .config import (
    RESOLUTION,
    L_FREE, L_OCC, L_MIN, L_MAX,
    COARSE_Z_MIN, COARSE_Z_MAX,
    MATCH_START_SCAN,
    MATCH_COARSE_XY,    MATCH_COARSE_STEP,
    MATCH_COARSE_THETA, MATCH_COARSE_TSTEP,
    MATCH_FINE_XY,      MATCH_FINE_STEP,
    MATCH_FINE_THETA,   MATCH_FINE_TSTEP,
)
from .ground_removal import remove_ground


class OccupancyMapper2D:
    """
    Builds a 2D log-odds occupancy grid from 3D LiDAR scans.

    Parameters
    ----------
    x_min, y_min : float
        World-coordinate lower-left corner (metres).
    nx, ny : int
        Grid dimensions (columns × rows).
    """

    def __init__(self, x_min: float, y_min: float, nx: int, ny: int):
        self._x_min  = float(x_min)
        self._y_min  = float(y_min)
        self._nx     = int(nx)
        self._ny     = int(ny)
        self._grid   = np.zeros((ny, nx), dtype=np.float32)
        self._n_scans = 0

    # ------------------------------------------------------------------
    # Per-scan entry point
    # ------------------------------------------------------------------

    def insert_scan(self, origin_odom: np.ndarray, pts_3d_odom: np.ndarray):
        """
        Process one LiDAR scan.

        Parameters
        ----------
        origin_odom  : (3,) float64 — sensor position in odom frame
        pts_3d_odom  : (N, 3) float64 — hit points in odom frame
                       (range-clipped and self-hits removed by caller)
        """
        if len(pts_3d_odom) == 0:
            self._n_scans += 1
            return

        # 1. Coarse Z pre-filter (fast, before RANSAC)
        pts = pts_3d_odom
        pts = pts[(pts[:, 2] > COARSE_Z_MIN) & (pts[:, 2] < COARSE_Z_MAX)]
        if len(pts) < 10:
            self._n_scans += 1
            return

        # 2. RANSAC ground removal → only obstacle-band points remain
        pts = remove_ground(pts)
        if len(pts) == 0:
            self._n_scans += 1
            return

        # 3. Project 3D → 2D (x, y only)
        pts2d    = pts[:, :2]
        origin2d = origin_odom[:2].copy()

        # 4. Scan-matching pose correction (once the map has enough data)
        if self._n_scans >= MATCH_START_SCAN:
            dx, dy, dtheta = self._match_scan(origin2d, pts2d)
            origin2d += np.array([dx, dy], dtype=np.float64)
            if dtheta != 0.0:
                c, s = np.cos(dtheta), np.sin(dtheta)
                R    = np.array([[c, -s], [s, c]])
                rel  = pts2d - origin2d
                pts2d = (R @ rel.T).T + origin2d

        # 5. 2-D ray casting
        self._raytrace_2d(origin2d, pts2d)
        self._n_scans += 1

    # ------------------------------------------------------------------
    # 2-D DDA ray casting
    # ------------------------------------------------------------------

    def _raytrace_2d(self, origin2d: np.ndarray, pts2d: np.ndarray):
        """
        Vectorised DDA ray casting — all rays in one scan share the same
        origin and are advanced together in each step.

        Free cells along each ray are decremented; the endpoint cell is
        incremented.  Uses a per-scan delta array + np.add.at so that
        duplicate index hits (rays crossing the same cell at the same
        step) accumulate correctly.
        """
        res = RESOLUTION
        o_c = (origin2d[0] - self._x_min) / res
        o_r = (origin2d[1] - self._y_min) / res

        e_c = (pts2d[:, 0] - self._x_min) / res
        e_r = (pts2d[:, 1] - self._y_min) / res

        dist_vox  = np.sqrt((e_c - o_c) ** 2 + (e_r - o_r) ** 2)
        n_steps   = np.maximum(dist_vox.astype(np.int64), 1)
        max_steps = int(n_steps.max()) if len(n_steps) else 0

        ny, nx = self._ny, self._nx
        delta  = np.zeros((ny, nx), dtype=np.float32)

        # Free cells along each ray (k=0 is origin; last active step is
        # one cell before the endpoint so the endpoint stays uncontested)
        for k in range(max_steps):
            active = k < n_steps
            if not active.any():
                break
            t  = k / n_steps[active]
            rc = np.round(o_r + t * (e_r[active] - o_r)).astype(np.int64)
            cc = np.round(o_c + t * (e_c[active] - o_c)).astype(np.int64)
            in_b = (rc >= 0) & (rc < ny) & (cc >= 0) & (cc < nx)
            if in_b.any():
                np.add.at(delta, (rc[in_b], cc[in_b]), L_FREE)

        # Occupied endpoints
        er_i = np.round(e_r).astype(np.int64)
        ec_i = np.round(e_c).astype(np.int64)
        in_b = (er_i >= 0) & (er_i < ny) & (ec_i >= 0) & (ec_i < nx)
        if in_b.any():
            # Cancel the free update the endpoint received (k steps, last
            # step lands on/near it) and apply occupied update instead.
            np.add.at(delta, (er_i[in_b], ec_i[in_b]), L_OCC - L_FREE)

        np.add(self._grid, delta, out=self._grid)
        np.clip(self._grid, L_MIN, L_MAX, out=self._grid)

    # ------------------------------------------------------------------
    # Scan matching
    # ------------------------------------------------------------------

    def _score(self, pts2d: np.ndarray) -> int:
        """Count how many pts2d land on currently occupied cells (log-odds > 0)."""
        cc    = ((pts2d[:, 0] - self._x_min) / RESOLUTION).astype(np.int32)
        rr    = ((pts2d[:, 1] - self._y_min) / RESOLUTION).astype(np.int32)
        valid = (rr >= 0) & (rr < self._ny) & (cc >= 0) & (cc < self._nx)
        if not valid.any():
            return 0
        return int((self._grid[rr[valid], cc[valid]] > 0).sum())

    def _match_scan(
        self, origin2d: np.ndarray, pts2d: np.ndarray
    ) -> tuple[float, float, float]:
        """
        Coarse-then-fine grid search to find the (dx, dy, dtheta) correction
        that maximises the overlap of the current scan with the accumulated map.

        Returns
        -------
        (dx, dy, dtheta) — translation (metres) and rotation (radians)
        """
        rel = pts2d - origin2d   # scan points relative to sensor, scan-frame

        best_score  = -1
        best_dx     = 0.0
        best_dy     = 0.0
        best_dtheta = 0.0

        # --- coarse grid search -------------------------------------------
        for dtheta in np.arange(
            -MATCH_COARSE_THETA, MATCH_COARSE_THETA + 1e-9, MATCH_COARSE_TSTEP
        ):
            c, s     = np.cos(dtheta), np.sin(dtheta)
            rotated  = (np.array([[c, -s], [s, c]]) @ rel.T).T + origin2d
            for dx in np.arange(
                -MATCH_COARSE_XY, MATCH_COARSE_XY + 1e-9, MATCH_COARSE_STEP
            ):
                for dy in np.arange(
                    -MATCH_COARSE_XY, MATCH_COARSE_XY + 1e-9, MATCH_COARSE_STEP
                ):
                    score = self._score(rotated + np.array([dx, dy]))
                    if score > best_score:
                        best_score, best_dx, best_dy, best_dtheta = (
                            score, dx, dy, dtheta
                        )

        # --- fine search around best coarse result ------------------------
        fine_dx, fine_dy, fine_dtheta = best_dx, best_dy, best_dtheta

        for dtheta in np.arange(
            best_dtheta - MATCH_FINE_THETA,
            best_dtheta + MATCH_FINE_THETA + 1e-9,
            MATCH_FINE_TSTEP,
        ):
            c, s    = np.cos(dtheta), np.sin(dtheta)
            rotated = (np.array([[c, -s], [s, c]]) @ rel.T).T + origin2d
            for dx in np.arange(
                best_dx - MATCH_FINE_XY, best_dx + MATCH_FINE_XY + 1e-9, MATCH_FINE_STEP
            ):
                for dy in np.arange(
                    best_dy - MATCH_FINE_XY,
                    best_dy + MATCH_FINE_XY + 1e-9,
                    MATCH_FINE_STEP,
                ):
                    score = self._score(rotated + np.array([dx, dy]))
                    if score > best_score:
                        best_score                = score
                        fine_dx, fine_dy, fine_dtheta = dx, dy, dtheta

        return fine_dx, fine_dy, fine_dtheta

    # ------------------------------------------------------------------
    # Accessors / export
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        occupied = int((self._grid > 0).sum())
        free     = int((self._grid < 0).sum())
        unknown  = int(self._grid.size) - occupied - free
        return {
            "occupied_cells" : occupied,
            "free_cells"     : free,
            "unknown_cells"  : unknown,
            "grid_shape"     : (self._ny, self._nx),
            "ram_mb"         : round(self._grid.nbytes / 1e6, 2),
            "scans_processed": self._n_scans,
        }

    def grid(self) -> np.ndarray:
        """Return the raw log-odds grid (ny × nx, float32)."""
        return self._grid

    def occupied_xy(self):
        """Return (x, y) world coordinates of all occupied cells (log-odds > 0)."""
        rows, cols = np.where(self._grid > 0)
        x = self._x_min + (cols + 0.5) * RESOLUTION
        y = self._y_min + (rows + 0.5) * RESOLUTION
        return x, y

    def save_png(self, path):
        """
        Save the 2D map as a greyscale PNG.

        Encoding: black=occupied, white=free, grey=unknown  (ROS costmap convention).
        """
        from PIL import Image
        img = np.full((self._ny, self._nx), 205, dtype=np.uint8)  # unknown = grey
        img[self._grid > 0] = 0                                    # occupied = black
        img[self._grid < 0] = 254                                  # free     = white
        Image.fromarray(np.flipud(img), mode="L").save(str(path))
        print(f"  Saved map PNG : {path}")
