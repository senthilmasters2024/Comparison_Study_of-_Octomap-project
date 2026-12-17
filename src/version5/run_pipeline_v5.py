"""
Version-5 pipeline runner — Multi-Resolution Hash Grid.

Reads the same ROS2 bag as V1/V2.  Produces:
  outputs/v5_timing.json   — per-scan timings + memory stats
  outputs/v5_map.png       — top-down 2D occupancy map image

Usage (from project root):
    python src/version5/run_pipeline_v5.py

Override paths with env vars:
    $env:BAG_PATH = "E:\\my_thesis_run"
    $env:OUT_DIR  = "E:\\my_thesis_run\\octomap-project\\outputs"
"""
from __future__ import annotations
import os, sys, json, time, tracemalloc
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys   import get_typestore, Stores

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR.parent))   # src/

import build_occupancy_grid as bog            # v1 preprocessing helpers

from version5.mapper import MultiResMapper
from version5.config import (
    MAX_RANGE, HEIGHT_MIN, HEIGHT_MAX,
    SCAN_STRIDE, POINT_STRIDE,
    BASE_FOOTPRINT_TO_RSLIDAR, RESOLUTION_FINE, COARSE_FACTOR,
)

BAG_PATH = Path(os.environ.get("BAG_PATH", r"E:\my_thesis_run"))
OUT_DIR  = Path(os.environ.get("OUT_DIR",  str(PROJECT_ROOT / "outputs")))
OUT_JSON = OUT_DIR / "v5_timing.json"
OUT_PNG  = OUT_DIR / "v5_map.png"


def main():
    print("=" * 60)
    print("VERSION-5 PIPELINE  (Multi-Resolution Hash Grid)")
    print("  Coarse 20cm for free space + Fine 5cm for surfaces")
    print("=" * 60)
    print(f"Bag    : {BAG_PATH}")
    print(f"Output : {OUT_DIR}")

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    t_total   = time.perf_counter()
    tracemalloc.start()

    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns    = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        # Step 1: load trajectory
        print("\nLoading trajectory from /tf ...")
        times, trans, rots = bog.load_trajectory(reader, tf_conns)
        print(f"  {len(times)} odom->base_footprint poses")

        # Step 2: coordinate origin
        pad   = MAX_RANGE + 1.0
        x_min = trans[:, 0].min() - pad
        y_min = trans[:, 1].min() - pad
        print(f"  Map origin: x_min={x_min:.2f}  y_min={y_min:.2f}")

        # Step 3: initialise V5 mapper
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        mapper = MultiResMapper(x_min, y_min)

        # Step 4: scan loop
        n_total     = sum(c.msgcount for c in lidar_conns)
        n_processed = 0
        scan_times  = []

        print(f"\nProcessing {n_total} messages "
              f"(every {SCAN_STRIDE}nd scan, every {POINT_STRIDE}rd point) ...")

        for i, (conn, ts, raw) in enumerate(reader.messages(connections=lidar_conns)):
            if i % SCAN_STRIDE != 0:
                continue
            msg = reader.deserialize(raw, conn.msgtype)
            t0  = time.perf_counter()

            p_bf, r_bf  = bog.pose_at(times, trans, rots, ts)
            origin_odom = p_bf + r_bf @ BASE_FOOTPRINT_TO_RSLIDAR

            pts_rslidar = bog.decode_pointcloud(msg)[::POINT_STRIDE]
            if len(pts_rslidar) == 0:
                n_processed += 1
                continue

            pts_odom = pts_rslidar @ r_bf.T + origin_odom
            rng      = np.linalg.norm(pts_odom - origin_odom, axis=1)
            pts_odom = pts_odom[rng < MAX_RANGE]
            keep     = (pts_odom[:, 2] > HEIGHT_MIN) & (pts_odom[:, 2] < HEIGHT_MAX)
            pts_odom = pts_odom[keep]
            if len(pts_odom) == 0:
                n_processed += 1
                continue

            mapper.insert_scan(origin_odom, pts_odom)
            scan_times.append(time.perf_counter() - t0)
            n_processed += 1

            if n_processed % 100 == 0:
                s      = mapper.stats()
                avg_ms = float(np.mean(scan_times[-100:])) * 1000
                print(f"  {n_processed}/{n_total//SCAN_STRIDE} scans "
                      f"| {avg_ms:.1f} ms/scan "
                      f"| coarse={s['coarse_active']:,}  fine={s['fine_active']:,} "
                      f"| RAM={s['total_hash_ram_mb']:.1f} MB")

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t_wall = time.perf_counter() - t_total

    # Final stats
    s = mapper.stats()
    avg_ms    = round(float(np.mean(scan_times))   * 1000, 2)
    median_ms = round(float(np.median(scan_times)) * 1000, 2)
    p95_ms    = round(float(np.percentile(scan_times, 95)) * 1000, 2)

    print(f"\n[V5 DONE]  {n_processed} scans in {t_wall:.1f}s")
    print(f"  avg ms/scan          : {avg_ms}")
    print(f"  median ms/scan       : {median_ms}")
    print(f"  P95 ms/scan          : {p95_ms}")
    print(f"  fine occupied voxels : {s['fine_occupied_voxels']:,}")
    print(f"  fine free voxels     : {s['fine_free_voxels']:,}")
    print(f"  coarse free entries  : {s['coarse_active']:,}")
    print(f"  coarse table RAM     : {s['coarse_ram_mb']:.1f} MB")
    print(f"  fine table RAM       : {s['fine_ram_mb']:.1f} MB")
    print(f"  total hash RAM       : {s['total_hash_ram_mb']:.1f} MB")
    print(f"  peak process RAM     : {peak_mem/1e6:.1f} MB")

    # Save top-down PNG
    _save_topdown_png(mapper, x_min, y_min, trans, OUT_PNG)

    # Save JSON
    result = {
        "implementation"            : "v5_multiresolution_hash_grid",
        "resolution_fine_m"         : RESOLUTION_FINE,
        "resolution_coarse_m"       : RESOLUTION_FINE * 4,
        "near_surface_zone_m"       : 0.30,
        "height_band_m"             : [HEIGHT_MIN, HEIGHT_MAX],
        "scan_stride"               : SCAN_STRIDE,
        "point_stride"              : POINT_STRIDE,
        "scans_processed"           : n_processed,
        "total_scans_in_bag"        : n_total,
        "fine_occupied_voxels"      : s["fine_occupied_voxels"],
        "fine_free_voxels"          : s["fine_free_voxels"],
        "coarse_free_entries"       : s["coarse_active"],
        "coarse_table_ram_mb"       : s["coarse_ram_mb"],
        "fine_table_ram_mb"         : s["fine_ram_mb"],
        "total_hash_ram_mb"         : s["total_hash_ram_mb"],
        "peak_process_ram_mb"       : round(peak_mem / 1e6, 2),
        "timing_total_s"            : round(t_wall, 2),
        "timing_per_scan_ms_avg"    : avg_ms,
        "timing_per_scan_ms_median" : median_ms,
        "timing_per_scan_ms_p95"    : p95_ms,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {OUT_JSON}")


def _save_topdown_png(mapper, x_min, y_min, trans, path):
    """
    Save a 3-state top-down 2D map:
      grey  (205) = unknown
      white (255) = confirmed free
      black (  0) = occupied
    Free is painted first so occupied always wins where both exist.
    """
    try:
        from PIL import Image
    except ImportError:
        print("  (Pillow not installed — skipping PNG export)")
        return

    pad   = 13.0
    x_max = trans[:, 0].max() + pad
    y_max = trans[:, 1].max() + pad
    res   = RESOLUTION_FINE
    cf    = COARSE_FACTOR

    nx = int(np.ceil((x_max - x_min) / res))
    ny = int(np.ceil((y_max - y_min) / res))
    img = np.full((ny, nx), 205, dtype=np.uint8)   # grey = unknown

    # ---- Coarse free (white) — each 20 cm cell fills a cf×cf pixel block ----
    cxs, cys = mapper.coarse_free_xy()
    c_cols = ((cxs - x_min) / res).astype(np.int32)
    c_rows = ((cys - y_min) / res).astype(np.int32)
    for dc in range(cf):
        for dr in range(cf):
            cc = c_cols + dc - cf // 2
            cr = c_rows + dr - cf // 2
            ok = (cr >= 0) & (cr < ny) & (cc >= 0) & (cc < nx)
            img[cr[ok], cc[ok]] = 255

    # ---- Fine free (white) ---------------------------------------------------
    fxs, fys = mapper.fine_free_xy()
    f_cols = ((fxs - x_min) / res).astype(np.int32)
    f_rows = ((fys - y_min) / res).astype(np.int32)
    ok = (f_rows >= 0) & (f_rows < ny) & (f_cols >= 0) & (f_cols < nx)
    img[f_rows[ok], f_cols[ok]] = 255

    # ---- Occupied (black) — painted last so it always wins ------------------
    xs, ys, _ = mapper.occupied_xyz()
    cols = ((xs - x_min) / res).astype(np.int32)
    rows = ((ys - y_min) / res).astype(np.int32)
    ok   = (rows >= 0) & (rows < ny) & (cols >= 0) & (cols < nx)
    img[rows[ok], cols[ok]] = 0

    Image.fromarray(np.flipud(img), mode="L").save(str(path))
    print(f"  Saved top-down map : {path}")


if __name__ == "__main__":
    main()
