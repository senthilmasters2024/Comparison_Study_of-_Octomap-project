"""
MultiResMapper — top-level V5 API.

Two hash tables:
  coarse_keys / coarse_vals  — 20 cm voxels, free space only
  fine_keys   / fine_vals    — 5 cm voxels,  near-surface free + occupied

Usage mirrors V2 SlidingWindowMapper:

    mapper = MultiResMapper(x_min, y_min)
    for each scan:
        mapper.insert_scan(origin_odom, pts_odom)
    stats = mapper.stats()
    x, y, z = mapper.occupied_xyz()
"""
from __future__ import annotations
from pathlib import Path

import numpy as np

from .config import (
    RESOLUTION_FINE, Z_RESOLUTION_FINE,
    HEIGHT_MIN, HEIGHT_MAX, N_LAYERS_FINE,
    COARSE_FACTOR, N_LAYERS_COARSE_MAX,
    MAX_RANGE,
    COARSE_TABLE_MASK, FINE_TABLE_MASK,
    L_FREE, L_OCC, L_MIN, L_MAX,
    NEAR_VOXELS,
)
from .hash_map   import (make_coarse_table, make_fine_table,
                         table_stats, export_fine_occupied_xyz,
                         export_fine_free_xy, export_coarse_free_xy)
from .raycast_v5 import process_scan_v5, warmup


class MultiResMapper:
    """
    Parameters
    ----------
    x_min, y_min : float
        World-coordinate origin (metres) — same convention as V1/V2.
    """

    def __init__(self, x_min: float, y_min: float):
        self._x_min   = float(x_min)
        self._y_min   = float(y_min)
        self._coarse_keys, self._coarse_vals = make_coarse_table()
        self._fine_keys,   self._fine_vals   = make_fine_table()
        self._n_scans = 0
        print("  [V5] Allocating tables: "
              f"coarse={self._coarse_keys.nbytes//1e6+self._coarse_vals.nbytes//1e6:.0f} MB  "
              f"fine={self._fine_keys.nbytes//1e6+self._fine_vals.nbytes//1e6:.0f} MB")
        print("  [V5] Compiling Numba JIT (first run only) ...")
        warmup(self._coarse_keys, self._coarse_vals,
               self._fine_keys,   self._fine_vals)

    # -----------------------------------------------------------------------
    # Per-scan entry point
    # -----------------------------------------------------------------------

    def insert_scan(self, origin_odom: np.ndarray, pts_odom: np.ndarray):
        """
        Process one LiDAR scan.

        Parameters
        ----------
        origin_odom : (3,) float64 — sensor position in odom frame
        pts_odom    : (N, 3) float64 — hit points in odom frame
                      (pre-filtered: self-hits removed, height-band cut,
                       range clipped — identical pre-processing to V2)
        """
        if len(pts_odom) == 0:
            self._n_scans += 1
            return

        # ---- Convert world coords → fine voxel indices -------------------
        def to_fine_vox(pts):
            vx = ((pts[:, 0] - self._x_min) / RESOLUTION_FINE).astype(np.int64)
            vy = ((pts[:, 1] - self._y_min) / RESOLUTION_FINE).astype(np.int64)
            vz = ((pts[:, 2] - HEIGHT_MIN)  / Z_RESOLUTION_FINE).astype(np.int64)
            return np.column_stack([vy, vx, vz])  # [vy, vx, vz] order

        origin_vox = np.array([
            int((origin_odom[1] - self._y_min) / RESOLUTION_FINE),
            int((origin_odom[0] - self._x_min) / RESOLUTION_FINE),
            int(np.clip((origin_odom[2] - HEIGHT_MIN) / Z_RESOLUTION_FINE,
                        0, N_LAYERS_FINE - 1)),
        ], dtype=np.int64)

        endpoints_vox = to_fine_vox(pts_odom)
        endpoints_vox[:, 2] = np.clip(endpoints_vox[:, 2], 0, N_LAYERS_FINE - 1)

        # ---- Numba JIT hot path ------------------------------------------
        process_scan_v5(
            origin_vox, endpoints_vox,
            self._coarse_keys, self._coarse_vals,
            self._fine_keys,   self._fine_vals,
            COARSE_TABLE_MASK, FINE_TABLE_MASK,
            L_FREE, L_OCC, L_MIN, L_MAX,
            NEAR_VOXELS, COARSE_FACTOR,
            N_LAYERS_FINE, N_LAYERS_COARSE_MAX,
        )
        self._n_scans += 1

    # -----------------------------------------------------------------------
    # Accessors
    # -----------------------------------------------------------------------

    def stats(self) -> dict:
        cs = table_stats(self._coarse_keys, self._coarse_vals, "coarse")
        fs = table_stats(self._fine_keys,   self._fine_vals,   "fine")
        total_ram = cs["ram_mb"] + fs["ram_mb"]
        return {
            "scans_processed"      : self._n_scans,
            "coarse_active"        : cs["active_entries"],
            "coarse_free_voxels"   : cs["free_voxels"],
            "coarse_load_pct"      : cs["load_pct"],
            "coarse_ram_mb"        : cs["ram_mb"],
            "fine_active"          : fs["active_entries"],
            "fine_occupied_voxels" : fs["occupied_voxels"],
            "fine_free_voxels"     : fs["free_voxels"],
            "fine_load_pct"        : fs["load_pct"],
            "fine_ram_mb"          : fs["ram_mb"],
            "total_hash_ram_mb"    : round(total_ram, 2),
        }

    def occupied_xyz(self):
        """Return (x, y, z) world coords of all occupied fine voxels."""
        return export_fine_occupied_xyz(
            self._fine_keys, self._fine_vals,
            self._x_min, self._y_min,
        )

    def fine_free_xy(self):
        """Return (x, y) world coords of confirmed-free fine voxels."""
        return export_fine_free_xy(
            self._fine_keys, self._fine_vals,
            self._x_min, self._y_min,
        )

    def coarse_free_xy(self):
        """Return (x, y) world coords of confirmed-free coarse voxels."""
        return export_coarse_free_xy(
            self._coarse_keys, self._coarse_vals,
            self._x_min, self._y_min,
        )
