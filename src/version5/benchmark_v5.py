"""
Fair benchmark: V2 (single-resolution hash) vs V5 (multi-resolution hash).

Both implementations run on EXACTLY the same scans from the same bag,
on the same machine, in the same Python process — so the comparison is
apples-to-apples.

Output:
  outputs/benchmark_v5.txt  — comparison table
  Console                   — live progress + final table

Usage:
    python src/version5/benchmark_v5.py

Override scan count:
    $env:BENCH_SCANS = "300"   (default: 300)
"""
from __future__ import annotations
import os, sys, time, tracemalloc
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys   import get_typestore, Stores

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

import build_occupancy_grid as bog

from version2.mapper import SlidingWindowMapper
from version2.config import (
    MAX_RANGE       as V2_MAX_RANGE,
    HEIGHT_MIN      as V2_HEIGHT_MIN,
    HEIGHT_MAX      as V2_HEIGHT_MAX,
    SCAN_STRIDE     as V2_SCAN_STRIDE,
    POINT_STRIDE    as V2_POINT_STRIDE,
    BASE_FOOTPRINT_TO_RSLIDAR as V2_BF_TO_RS,
)

from version5.mapper import MultiResMapper
from version5.config import (
    MAX_RANGE       as V5_MAX_RANGE,
    HEIGHT_MIN      as V5_HEIGHT_MIN,
    HEIGHT_MAX      as V5_HEIGHT_MAX,
    SCAN_STRIDE     as V5_SCAN_STRIDE,
    POINT_STRIDE    as V5_POINT_STRIDE,
    BASE_FOOTPRINT_TO_RSLIDAR as V5_BF_TO_RS,
)

BAG_PATH    = Path(os.environ.get("BAG_PATH", r"E:\my_thesis_run"))
OUT_DIR     = Path(os.environ.get("OUT_DIR",  str(PROJECT_ROOT / "outputs")))
BENCH_SCANS = int(os.environ.get("BENCH_SCANS", "300"))
OUT_TXT     = OUT_DIR / "benchmark_v5.txt"


def run_one(label, MapperClass, mapper_kwargs, cfg, reader,
            tf_times, tf_trans, tf_rots, lidar_conns, n_scans):
    """Run one mapper on the first n_scans processed scans. Returns metrics dict."""
    print(f"\n--- Running {label} on {n_scans} scans ---")

    mapper = MapperClass(**mapper_kwargs)
    scan_times = []
    tracemalloc.start()
    n_processed = 0

    for i, (conn, ts, raw) in enumerate(reader.messages(connections=lidar_conns)):
        if n_processed >= n_scans:
            break
        if i % cfg["scan_stride"] != 0:
            continue

        msg = reader.deserialize(raw, conn.msgtype)
        t0  = time.perf_counter()

        p_bf, r_bf  = bog.pose_at(tf_times, tf_trans, tf_rots, ts)
        origin_odom = p_bf + r_bf @ cfg["bf_to_rs"]

        pts = bog.decode_pointcloud(msg)[::cfg["point_stride"]]
        if len(pts) == 0:
            n_processed += 1
            continue

        pts = pts @ r_bf.T + origin_odom
        rng = np.linalg.norm(pts - origin_odom, axis=1)
        pts = pts[rng < cfg["max_range"]]
        keep = (pts[:, 2] > cfg["h_min"]) & (pts[:, 2] < cfg["h_max"])
        pts = pts[keep]
        if len(pts) == 0:
            n_processed += 1
            continue

        mapper.insert_scan(origin_odom, pts)
        scan_times.append(time.perf_counter() - t0)
        n_processed += 1

        if n_processed % 50 == 0:
            avg = float(np.mean(scan_times[-50:])) * 1000
            print(f"  {n_processed}/{n_scans}  {avg:.1f} ms/scan")

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    s = mapper.stats()
    return {
        "label"       : label,
        "scans"       : n_processed,
        "avg_ms"      : round(float(np.mean(scan_times))   * 1000, 2),
        "median_ms"   : round(float(np.median(scan_times)) * 1000, 2),
        "p95_ms"      : round(float(np.percentile(scan_times, 95)) * 1000, 2),
        "peak_ram_mb" : round(peak_mem / 1e6, 2),
        "stats"       : s,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    print("=" * 65)
    print(f"V2 vs V5 BENCHMARK  ({BENCH_SCANS} scans each, same bag)")
    print("=" * 65)

    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns    = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        print("Loading trajectory ...")
        tf_times, tf_trans, tf_rots = bog.load_trajectory(reader, tf_conns)

        pad   = V2_MAX_RANGE + 1.0
        x_min = tf_trans[:, 0].min() - pad
        y_min = tf_trans[:, 1].min() - pad

        v2_cfg = dict(scan_stride=V2_SCAN_STRIDE, point_stride=V2_POINT_STRIDE,
                      max_range=V2_MAX_RANGE, h_min=V2_HEIGHT_MIN,
                      h_max=V2_HEIGHT_MAX, bf_to_rs=V2_BF_TO_RS)

        v5_cfg = dict(scan_stride=V5_SCAN_STRIDE, point_stride=V5_POINT_STRIDE,
                      max_range=V5_MAX_RANGE, h_min=V5_HEIGHT_MIN,
                      h_max=V5_HEIGHT_MAX, bf_to_rs=V5_BF_TO_RS)

        tile_dir = OUT_DIR / "v2_tiles_bench"

        # Run V2
        r2 = run_one(
            "V2 (single-res hash)",
            SlidingWindowMapper,
            dict(x_min=x_min, y_min=y_min, tile_dir=tile_dir),
            v2_cfg, reader,
            tf_times, tf_trans, tf_rots,
            lidar_conns, BENCH_SCANS,
        )

        # Run V5
        r5 = run_one(
            "V5 (multi-res hash)",
            MultiResMapper,
            dict(x_min=x_min, y_min=y_min),
            v5_cfg, reader,
            tf_times, tf_trans, tf_rots,
            lidar_conns, BENCH_SCANS,
        )

    # ---- Report ------------------------------------------------------------
    s2 = r2["stats"]
    s5 = r5["stats"]

    occ_v2 = s2.get("occupied_voxels", s2.get("fine_occupied_voxels", "?"))
    occ_v5 = s5.get("fine_occupied_voxels", "?")
    ram_v2 = s2.get("ram_mb", "?")
    ram_v5 = s5.get("total_hash_ram_mb", "?")

    speedup = round(r2["avg_ms"] / r5["avg_ms"], 2) if r5["avg_ms"] > 0 else "?"

    lines = [
        "=" * 65,
        f"  V2 vs V5 Benchmark — {BENCH_SCANS} scans, same ROS2 bag",
        "=" * 65,
        f"  {'Metric':<35} {'V2':>10}  {'V5':>10}",
        "-" * 65,
        f"  {'Resolution (free space)':<35} {'0.05 m':>10}  {'0.20 m':>10}",
        f"  {'Resolution (surfaces)':<35} {'0.05 m':>10}  {'0.05 m':>10}",
        f"  {'Avg ms/scan':<35} {r2['avg_ms']:>10}  {r5['avg_ms']:>10}",
        f"  {'Median ms/scan':<35} {r2['median_ms']:>10}  {r5['median_ms']:>10}",
        f"  {'P95 ms/scan':<35} {r2['p95_ms']:>10}  {r5['p95_ms']:>10}",
        f"  {'Peak RAM (MB)':<35} {r2['peak_ram_mb']:>10}  {r5['peak_ram_mb']:>10}",
        f"  {'Hash table RAM (MB)':<35} {ram_v2!s:>10}  {ram_v5!s:>10}",
        f"  {'Occupied voxels (fine)':<35} {occ_v2!s:>10}  {occ_v5!s:>10}",
        "-" * 65,
        f"  V5 speedup vs V2: {speedup}x",
        f"  Real-time capable (<20 ms): "
        f"V2={'YES' if r2['avg_ms']<20 else 'NO'}  "
        f"V5={'YES' if r5['avg_ms']<20 else 'NO'}",
        "=" * 65,
        "",
        "For reference (from full run reports):",
        "  OctoMap C++ (graph2tree.exe): ~55 ms/scan, 17.0 MB RAM",
        "  V1 Dense (NumPy):             ~72 ms/scan, 88.7 MB RAM",
        "",
        "V5 design: free space stored at 20cm (coarse hash table),",
        "  surfaces stored at 5cm (fine hash table).",
        "  Inspired by: Muller et al. 2022, Instant-NGP multiresolution hash.",
        "  Probabilistic model: Hornung et al. 2013, OctoMap (unchanged).",
    ]

    report = "\n".join(lines)
    print("\n" + report)

    with open(OUT_TXT, "w") as f:
        f.write(report + "\n")
    print(f"\nSaved: {OUT_TXT}")


if __name__ == "__main__":
    main()
