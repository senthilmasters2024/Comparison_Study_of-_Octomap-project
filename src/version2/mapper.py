"""
SlidingWindowMapper — top-level API combining:
  • Numba JIT hash table  (hash_map.py)
  • Numba JIT ray casting (raycast.py)
  • Sliding window manager (sliding_window.py)

Usage (mirrors v1 build_occupancy_grid.py interface):

    mapper = SlidingWindowMapper(x_min, y_min, tile_dir)
    for each scan:
        mapper.insert_scan(origin_odom, pts_odom)
    stats = mapper.stats()
    x, y, z = mapper.occupied_xyz()
"""
from __future__ import annotations
from pathlib import Path

import numpy as np

from .config import (
    RESOLUTION, Z_RESOLUTION, HEIGHT_MIN, HEIGHT_MAX, N_LAYERS,
    MAX_RANGE, TABLE_MASK, L_FREE, L_OCC, L_MIN, L_MAX,
)
from .hash_map      import make_table, table_stats, export_occupied_xyz
from .raycast       import process_scan, warmup
from .sliding_window import SlidingWindowManager


class SlidingWindowMapper:
    """
    Parameters
    ----------
    x_min, y_min : float
        World-coordinate origin (from trajectory pre-scan, same as v1).
    tile_dir : Path
        Where evicted tile archives are stored on disk.
    """

    def __init__(self, x_min: float, y_min: float, tile_dir: Path):
        self._x_min    = x_min
        self._y_min    = y_min
        self._keys, self._vals = make_table()
        self._window   = SlidingWindowManager(
            self._keys, self._vals, tile_dir, x_min, y_min
        )
        self._n_scans  = 0
        print("  [v2] Compiling Numba JIT functions (first run only) ...")
        warmup()

    # -----------------------------------------------------------------------
    # Main per-scan entry point
    # -----------------------------------------------------------------------

    def insert_scan(self, origin_odom: np.ndarray, pts_odom: np.ndarray):
        """
        Process one LiDAR scan.

        Parameters
        ----------
        origin_odom : (3,) float64 — sensor position in odom frame
        pts_odom    : (N, 3) float64 — LiDAR hit points in odom frame
                      (already filtered: self-hits removed, height-band cut,
                       range clipped — same pre-processing as v1)
        """
        if len(pts_odom) == 0:
            return

        # --- Update sliding window centre ---------------------------------
        self._window.update_center(origin_odom[0], origin_odom[1])

        # --- Convert world coords → voxel indices -------------------------
        def to_vox(pts):
            vx = ((pts[:, 0] - self._x_min) / RESOLUTION).astype(np.int64)
            vy = ((pts[:, 1] - self._y_min) / RESOLUTION).astype(np.int64)
            vz = ((pts[:, 2] - HEIGHT_MIN)  / Z_RESOLUTION).astype(np.int64)
            return np.column_stack([vy, vx, vz])   # [vy, vx, vz] order

        origin_vox = np.array([
            int((origin_odom[1] - self._y_min) / RESOLUTION),
            int((origin_odom[0] - self._x_min) / RESOLUTION),
            int(np.clip((origin_odom[2] - HEIGHT_MIN) / Z_RESOLUTION, 0, N_LAYERS - 1)),
        ], dtype=np.int64)

        endpoints_vox = to_vox(pts_odom)

        # Clip voxel indices to sane range (avoids hash table pollution from
        # stray points just outside the height band or grid bounds)
        endpoints_vox[:, 2] = np.clip(endpoints_vox[:, 2], 0, N_LAYERS - 1)

        # --- Numba JIT hot path -------------------------------------------
        process_scan(
            origin_vox, endpoints_vox,
            self._keys, self._vals,
            TABLE_MASK, L_FREE, L_OCC, L_MIN, L_MAX,
        )

        self._n_scans += 1

    # -----------------------------------------------------------------------
    # Accessors
    # -----------------------------------------------------------------------

    def stats(self) -> dict:
        s = table_stats(self._keys, self._vals)
        s["scans_processed"]  = self._n_scans
        s["active_tiles"]     = self._window.n_active_tiles
        return s

    def occupied_xyz(self):
        """Return (x, y, z) world coords of all occupied voxels."""
        return export_occupied_xyz(
            self._keys, self._vals,
            self._x_min, self._y_min,
            RESOLUTION, Z_RESOLUTION, HEIGHT_MIN,
        )

    def to_octomap_bt(self, out_path: Path):
        """Export the current map state as a .bt file octovis can open."""
        import octomap
        from .config import L_MIN as LMN, L_MAX as LMX

        tree = octomap.OcTree(RESOLUTION)
        tree.setProbHit(0.7);  tree.setProbMiss(0.4)
        tree.setClampingThresMin(0.1192); tree.setClampingThresMax(0.971)

        active = self._keys != -1
        pk    = self._keys[active]
        pv    = self._vals[active]

        vys = (pk >> np.int64(32)).astype(np.int64)
        vxs = ((pk >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.int64)
        vzs = (pk & np.int64(0xFF)).astype(np.int64)

        xs = self._x_min + (vxs + 0.5) * RESOLUTION
        ys = self._y_min + (vys + 0.5) * RESOLUTION
        zs = HEIGHT_MIN  + (vzs + 0.5) * Z_RESOLUTION
        pts = np.column_stack([xs, ys, zs]).astype(np.float64)

        occupied = pv > 0
        for i in range(len(pts)):
            node = tree.updateNode(pts[i], bool(occupied[i]))
            node.setValue(float(pv[i]))

        tree.updateInnerOccupancy()
        tree.writeBinary(str(out_path).encode())
        print(f"  Exported {out_path.name}  ({out_path.stat().st_size/1e6:.2f} MB)")
