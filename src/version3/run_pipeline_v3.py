"""
Version-3 pipeline runner — 2D occupancy grid with RANSAC ground removal
                             and scan matching.

Reads the same thesis ROS2 bag as v1/v2 and produces:
  outputs/v3_map.png          — 2D occupancy grid image (black/white/grey)
  outputs/v3_map.npy          — raw log-odds grid (float32, ny × nx)
  outputs/v3_timing.json      — per-scan timings + stats

Usage (from project root):
    python src/version3/run_pipeline_v3.py

Override paths with env vars (PowerShell):
    $env:BAG_PATH = "E:\\my_thesis_run"
    $env:OUT_DIR  = "E:\\my_thesis_run\\octomap-project\\outputs"
"""
from __future__ import annotations

import os
import sys
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys   import get_typestore, Stores

# --- make v1 shared helpers importable -----------------------------------
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR.parent))   # adds src/ to sys.path
import build_occupancy_grid as bog           # trajectory + decode helpers

from version3.mapper import OccupancyMapper2D
from version3.config import (
    MAX_RANGE,
    SCAN_STRIDE, POINT_STRIDE,
    BASE_FOOTPRINT_TO_RSLIDAR,
    RESOLUTION,
)

BAG_PATH = Path(os.environ.get("BAG_PATH", r"E:\my_thesis_run"))
OUT_DIR  = Path(os.environ.get("OUT_DIR",  str(PROJECT_ROOT / "outputs")))
OUT_PNG  = OUT_DIR / "v3_map.png"
OUT_NPY  = OUT_DIR / "v3_map.npy"
OUT_JSON = OUT_DIR / "v3_timing.json"


def main():
    print("=" * 60)
    print("VERSION-3 PIPELINE  (2D grid + RANSAC ground removal + scan matching)")
    print("=" * 60)
    print(f"Bag    : {BAG_PATH}")
    print(f"Output : {OUT_DIR}")

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    t_total   = time.perf_counter()
    tracemalloc.start()

    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns    = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        # Step 1: load trajectory (identical to v1/v2)
        print("\nLoading trajectory from /tf ...")
        times, trans, rots = bog.load_trajectory(reader, tf_conns)
        print(f"  {len(times)} odom->base_footprint poses")

        # Step 2: compute 2D grid dimensions from trajectory bounding box
        pad   = MAX_RANGE + 1.0
        x_min = trans[:, 0].min() - pad
        y_min = trans[:, 1].min() - pad
        x_max = trans[:, 0].max() + pad
        y_max = trans[:, 1].max() + pad
        nx    = int(np.ceil((x_max - x_min) / RESOLUTION))
        ny    = int(np.ceil((y_max - y_min) / RESOLUTION))
        print(f"  Map origin : x_min={x_min:.2f}  y_min={y_min:.2f}")
        print(f"  Grid size  : {nx} × {ny} cells  "
              f"({nx * RESOLUTION:.1f} m × {ny * RESOLUTION:.1f} m)")
        print(f"  Grid RAM   : {nx * ny * 4 / 1e6:.1f} MB")

        # Step 3: initialise mapper
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        mapper = OccupancyMapper2D(x_min, y_min, nx, ny)

        # Step 4: scan loop
        n_total     = sum(c.msgcount for c in lidar_conns)
        n_processed = 0
        scan_times  = []
        t_scan_start = time.perf_counter()

        print(f"\nProcessing {n_total} messages "
              f"(every {SCAN_STRIDE}nd scan, every {POINT_STRIDE}rd point) ...")

        for i, (conn, ts, raw) in enumerate(reader.messages(connections=lidar_conns)):
            if i % SCAN_STRIDE != 0:
                continue
            msg = reader.deserialize(raw, conn.msgtype)
            t0  = time.perf_counter()

            # Pose lookup (nearest-neighbour, same as v1/v2)
            p_bf, r_bf   = bog.pose_at(times, trans, rots, ts)
            origin_odom  = p_bf + r_bf @ BASE_FOOTPRINT_TO_RSLIDAR

            # Decode + self-hit removal (identical to v1/v2)
            pts_rslidar = bog.decode_pointcloud(msg)[::POINT_STRIDE]
            if len(pts_rslidar) == 0:
                n_processed += 1
                continue

            # Transform to odom frame
            pts_odom = pts_rslidar @ r_bf.T + origin_odom

            # Range clip only — ground removal is done inside the mapper
            rng      = np.linalg.norm(pts_odom - origin_odom, axis=1)
            pts_odom = pts_odom[rng < MAX_RANGE]

            # v3 hot path
            mapper.insert_scan(origin_odom, pts_odom)

            scan_times.append(time.perf_counter() - t0)
            n_processed += 1

            if n_processed % 100 == 0:
                elapsed = time.perf_counter() - t_scan_start
                avg_ms  = float(np.mean(scan_times[-100:])) * 1000
                eta     = (n_total // SCAN_STRIDE - n_processed) * avg_ms / 1000
                s       = mapper.stats()
                print(f"  {n_processed}/{n_total // SCAN_STRIDE} scans "
                      f"| {avg_ms:.1f} ms/scan "
                      f"| occupied={s['occupied_cells']:,} cells "
                      f"| elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t_wall = time.perf_counter() - t_total

    # Final stats
    stats = mapper.stats()
    print(f"\n[V3 DONE]  {n_processed} scans in {t_wall:.1f}s")
    print(f"  occupied cells : {stats['occupied_cells']:,}")
    print(f"  free cells     : {stats['free_cells']:,}")
    print(f"  unknown cells  : {stats['unknown_cells']:,}")
    print(f"  grid shape     : {stats['grid_shape']}")
    print(f"  grid RAM       : {stats['ram_mb']:.1f} MB")
    print(f"  peak process   : {peak_mem / 1e6:.1f} MB")
    print(f"  avg ms/scan    : {float(np.mean(scan_times)) * 1000:.1f} ms")
    print(f"  median ms/scan : {float(np.median(scan_times)) * 1000:.1f} ms")

    # Export PNG map
    mapper.save_png(OUT_PNG)

    # Export raw log-odds grid
    np.save(str(OUT_NPY), mapper.grid())
    print(f"  Saved log-odds : {OUT_NPY}")

    # Save timing JSON
    result = {
        "implementation"            : "v3_2d_grid_ransac_scan_matching",
        "resolution_m"              : RESOLUTION,
        "scan_stride"               : SCAN_STRIDE,
        "point_stride"              : POINT_STRIDE,
        "scans_processed"           : n_processed,
        "total_scans_in_bag"        : n_total,
        "grid_shape_ny_nx"          : list(stats["grid_shape"]),
        "occupied_cells"            : stats["occupied_cells"],
        "free_cells"                : stats["free_cells"],
        "unknown_cells"             : stats["unknown_cells"],
        "grid_ram_mb"               : stats["ram_mb"],
        "peak_process_ram_mb"       : round(peak_mem / 1e6, 2),
        "timing_total_s"            : round(t_wall, 2),
        "timing_per_scan_ms_avg"    : round(float(np.mean(scan_times))   * 1000, 2),
        "timing_per_scan_ms_median" : round(float(np.median(scan_times)) * 1000, 2),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved timing   : {OUT_JSON}")

    print(f"\nView the map:")
    print(f"  {OUT_PNG}")


if __name__ == "__main__":
    main()
