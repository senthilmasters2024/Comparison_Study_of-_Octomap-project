"""
Version-2 pipeline runner — Sliding Window + Hash Table + Numba JIT.

Reads the same thesis ROS2 bag as v1, produces:
  outputs/v2_map.bt          — octovis-ready map
  outputs/v2_timing.json     — per-scan timings + memory stats

Usage (from project root):
    python src/version2/run_pipeline_v2.py

Set env vars to override paths:
    $env:BAG_PATH = "E:\\my_thesis_run"
    $env:OUT_DIR  = "E:\\my_thesis_run\\octomap-project\\outputs"
"""
from __future__ import annotations
import os, sys, json, time, tracemalloc
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys   import get_typestore, Stores

# Make v1 helpers importable (self-hit filter, trajectory, decode)
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR.parent))   # src/
import build_occupancy_grid as bog            # v1 preprocessing helpers

from version2.mapper import SlidingWindowMapper
from version2.config import (
    MAX_RANGE, HEIGHT_MIN, HEIGHT_MAX,
    SCAN_STRIDE, POINT_STRIDE,
    BASE_FOOTPRINT_TO_RSLIDAR, RESOLUTION,
)

BAG_PATH  = Path(os.environ.get("BAG_PATH", r"E:\my_thesis_run"))  # folder with metadata.yaml + .db3
OUT_DIR   = Path(os.environ.get("OUT_DIR",  str(PROJECT_ROOT / "outputs")))
TILE_DIR  = OUT_DIR / "v2_tiles"
OUT_BT    = OUT_DIR / "v2_map.bt"
OUT_JSON  = OUT_DIR / "v2_timing.json"


def main():
    print("=" * 60)
    print("VERSION-2 PIPELINE  (Sliding Window + Hash + Numba JIT)")
    print("=" * 60)
    print(f"Bag    : {BAG_PATH}")
    print(f"Output : {OUT_DIR}")

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    t_total = time.perf_counter()
    tracemalloc.start()

    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns    = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        # ---- Step 1: load trajectory (identical to v1) -------------------
        print("\nLoading trajectory from /tf ...")
        times, trans, rots = bog.load_trajectory(reader, tf_conns)
        print(f"  {len(times)} odom->base_footprint poses")

        # ---- Step 2: compute coordinate origin from trajectory -----------
        pad   = MAX_RANGE + 1.0
        x_min = trans[:, 0].min() - pad
        y_min = trans[:, 1].min() - pad
        print(f"  Map origin: x_min={x_min:.2f}  y_min={y_min:.2f}")

        # ---- Step 3: initialise v2 mapper --------------------------------
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        mapper = SlidingWindowMapper(x_min, y_min, TILE_DIR)

        # ---- Step 4: scan loop -------------------------------------------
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

            # Pose lookup
            p_bf, r_bf = bog.pose_at(times, trans, rots, ts)
            origin_odom = p_bf + r_bf @ BASE_FOOTPRINT_TO_RSLIDAR

            # Decode + filter (identical to v1)
            pts_rslidar = bog.decode_pointcloud(msg)[::POINT_STRIDE]
            if len(pts_rslidar) == 0:
                n_processed += 1
                continue

            pts_odom = pts_rslidar @ r_bf.T + origin_odom

            # Range clip
            rng  = np.linalg.norm(pts_odom - origin_odom, axis=1)
            pts_odom = pts_odom[rng < MAX_RANGE]

            # Height-band cut
            keep = (pts_odom[:, 2] > HEIGHT_MIN) & (pts_odom[:, 2] < HEIGHT_MAX)
            pts_odom = pts_odom[keep]
            if len(pts_odom) == 0:
                n_processed += 1
                continue

            # --- v2 hot path ----------------------------------------------
            mapper.insert_scan(origin_odom, pts_odom)

            scan_times.append(time.perf_counter() - t0)
            n_processed += 1

            if n_processed % 100 == 0:
                elapsed = time.perf_counter() - t_scan_start
                avg_ms  = float(np.mean(scan_times[-100:])) * 1000
                eta     = (n_total // SCAN_STRIDE - n_processed) * avg_ms / 1000
                s       = mapper.stats()
                print(f"  {n_processed}/{n_total//SCAN_STRIDE} scans "
                      f"| {avg_ms:.1f} ms/scan "
                      f"| active={s['active_entries']:,} voxels "
                      f"| load={s['load_factor_pct']}% "
                      f"| elapsed={elapsed:.0f}s ETA={eta:.0f}s")

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t_wall = time.perf_counter() - t_total

    # ---- Final stats -----------------------------------------------------
    stats = mapper.stats()
    print(f"\n[V2 DONE]  {n_processed} scans in {t_wall:.1f}s")
    print(f"  occupied voxels : {stats['occupied_voxels']:,}")
    print(f"  free voxels     : {stats['free_voxels']:,}")
    print(f"  active entries  : {stats['active_entries']:,}")
    print(f"  hash load       : {stats['load_factor_pct']}%")
    print(f"  hash table RAM  : {stats['ram_mb']:.1f} MB  "
          f"(keys+vals arrays, bounded by TABLE_SIZE)")
    print(f"  peak process RAM: {peak_mem/1e6:.1f} MB")
    print(f"  avg ms/scan     : {float(np.mean(scan_times))*1000:.1f} ms")
    print(f"  median ms/scan  : {float(np.median(scan_times))*1000:.1f} ms")

    # ---- Export .bt for octovis ------------------------------------------
    print(f"\nExporting {OUT_BT.name} ...")
    mapper.to_octomap_bt(OUT_BT)

    # ---- Save timing JSON ------------------------------------------------
    result = {
        "implementation"       : "v2_sliding_window_hash_numba",
        "resolution_m"         : RESOLUTION,
        "height_band_m"        : [HEIGHT_MIN, HEIGHT_MAX],
        "scan_stride"          : SCAN_STRIDE,
        "point_stride"         : POINT_STRIDE,
        "scans_processed"      : n_processed,
        "total_scans_in_bag"   : n_total,
        "occupied_voxels"      : stats["occupied_voxels"],
        "free_voxels"          : stats["free_voxels"],
        "active_hash_entries"  : stats["active_entries"],
        "hash_load_factor_pct" : stats["load_factor_pct"],
        "hash_table_ram_mb"    : stats["ram_mb"],
        "peak_process_ram_mb"  : round(peak_mem / 1e6, 2),
        "timing_total_s"       : round(t_wall, 2),
        "timing_per_scan_ms_avg"   : round(float(np.mean(scan_times))   * 1000, 2),
        "timing_per_scan_ms_median": round(float(np.median(scan_times)) * 1000, 2),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved timing: {OUT_JSON}")

    print(f"\nOpen in octovis:")
    print(f"  octovis {OUT_BT}")


if __name__ == "__main__":
    main()
