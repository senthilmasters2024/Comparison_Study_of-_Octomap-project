"""
Side-by-side benchmark: V1 Dense vs V1 Sparse vs V2 Proposed.

Runs the same first N scans from the thesis bag through all three
implementations, measures ms/scan and peak RAM, and prints a
comparison table ready to paste into a thesis.

Usage (from project root):
    python src/version2/benchmark.py

Optional override — number of scans to test:
    python src/version2/benchmark.py 200
"""
from __future__ import annotations
import os, sys, time, tracemalloc
from pathlib import Path
from typing import Tuple

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys   import get_typestore, Stores

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR.parent))   # src/

import build_occupancy_grid as bog
import sparse_occupancy_grid as sog
from version2.mapper import SlidingWindowMapper
from version2.config import (
    MAX_RANGE, HEIGHT_MIN, HEIGHT_MAX,
    SCAN_STRIDE, POINT_STRIDE,
    BASE_FOOTPRINT_TO_RSLIDAR, RESOLUTION,
    Z_RESOLUTION, N_LAYERS, L_OCC, L_FREE, L_MIN, L_MAX,
)

BAG_PATH   = Path(os.environ.get("BAG_PATH", r"E:\my_thesis_run"))  # folder with metadata.yaml + .db3
N_SCANS    = int(sys.argv[1]) if len(sys.argv) > 1 else 300


# ===========================================================================
# Helpers for V1 dense (inline — avoids the full bog.main() side effects)
# ===========================================================================

def run_dense(scans, x_min, y_min, grid_x, grid_y):
    """Runs v1 dense exactly like build_occupancy_grid.py but inline."""
    log_odds  = np.zeros((grid_y, grid_x, N_LAYERS), dtype=np.float32)
    times_ms  = []

    for origin_odom, pts_odom in scans:
        t0 = time.perf_counter()

        origin_rc = np.array([
            (origin_odom[1] - y_min) / RESOLUTION,
            (origin_odom[0] - x_min) / RESOLUTION,
            np.clip((origin_odom[2] - HEIGHT_MIN) / Z_RESOLUTION, 0, N_LAYERS - 1),
        ])

        rows = ((pts_odom[:, 1] - y_min) / RESOLUTION).astype(int)
        cols = ((pts_odom[:, 0] - x_min) / RESOLUTION).astype(int)
        lyrs = np.clip(
            ((pts_odom[:, 2] - HEIGHT_MIN) / Z_RESOLUTION).astype(int),
            0, N_LAYERS - 1,
        )

        grid_shape = (grid_y, grid_x, N_LAYERS)
        endpoints_rcz = np.column_stack([rows, cols, lyrs])
        origin_rcz    = origin_rc

        # Free-voxel ray cast (same as v1)
        free_r, free_c, free_z = bog.raycast_free_voxels_3d(
            origin_rcz, endpoints_rcz, grid_shape)

        delta_arr = np.full(len(free_r), L_FREE, dtype=np.float32)
        np.add.at(log_odds, (free_r, free_c, free_z), delta_arr)

        # Occupied endpoints
        valid = (
            (rows >= 0) & (rows < grid_y) &
            (cols >= 0) & (cols < grid_x) &
            (lyrs >= 0) & (lyrs < N_LAYERS)
        )
        np.add.at(log_odds, (rows[valid], cols[valid], lyrs[valid]), L_OCC)

        np.clip(log_odds, L_MIN, L_MAX, out=log_odds)
        times_ms.append((time.perf_counter() - t0) * 1000)

    occ = int((log_odds > 0).sum())
    return times_ms, occ, log_odds


# ===========================================================================
# Helpers for V1 sparse (inline)
# ===========================================================================

def run_sparse(scans, x_min, y_min, grid_x, grid_y):
    """Runs v1 sparse exactly like sparse_occupancy_grid.py but inline."""
    g_keys = np.empty(0, dtype=np.int64)
    g_vals = np.empty(0, dtype=np.float32)
    times_ms = []

    for origin_odom, pts_odom in scans:
        t0 = time.perf_counter()

        origin_rc = np.array([
            (origin_odom[1] - y_min) / RESOLUTION,
            (origin_odom[0] - x_min) / RESOLUTION,
            np.clip((origin_odom[2] - HEIGHT_MIN) / Z_RESOLUTION, 0, N_LAYERS - 1),
        ])

        rows = ((pts_odom[:, 1] - y_min) / RESOLUTION).astype(int)
        cols = ((pts_odom[:, 0] - x_min) / RESOLUTION).astype(int)
        lyrs = np.clip(
            ((pts_odom[:, 2] - HEIGHT_MIN) / Z_RESOLUTION).astype(int),
            0, N_LAYERS - 1,
        )

        grid_shape = (grid_y, grid_x, N_LAYERS)
        endpoints_rcz = np.column_stack([rows, cols, lyrs])
        origin_rcz    = origin_rc

        free_r, free_c, free_z = bog.raycast_free_voxels_3d(
            origin_rcz, endpoints_rcz, grid_shape)

        # Build per-scan delta arrays
        valid = (
            (rows >= 0) & (rows < grid_y) &
            (cols >= 0) & (cols < grid_x)
        )
        new_keys = np.concatenate([
            sog.pack_keys(free_r.astype(np.int32), free_c.astype(np.int32),
                          free_z.astype(np.int32)),
            sog.pack_keys(rows[valid].astype(np.int32),
                          cols[valid].astype(np.int32),
                          lyrs[valid].astype(np.int32)),
        ])
        new_deltas = np.concatenate([
            np.full(len(free_r), L_FREE, dtype=np.float32),
            np.full(valid.sum(), L_OCC,  dtype=np.float32),
        ])
        g_keys, g_vals = sog.merge_into_sparse(g_keys, g_vals, new_keys, new_deltas)

        times_ms.append((time.perf_counter() - t0) * 1000)

    occ = int((g_vals > 0).sum())
    return times_ms, occ, g_keys, g_vals


# ===========================================================================
# Helpers for V2 proposed
# ===========================================================================

def run_v2(scans, x_min, y_min):
    mapper   = SlidingWindowMapper(x_min, y_min,
                                    SCRIPT_DIR.parent.parent / "outputs" / "bench_tiles")
    times_ms = []
    for origin_odom, pts_odom in scans:
        t0 = time.perf_counter()
        mapper.insert_scan(origin_odom, pts_odom)
        times_ms.append((time.perf_counter() - t0) * 1000)

    s   = mapper.stats()
    occ = s["occupied_voxels"]
    return times_ms, occ, mapper


# ===========================================================================
# Load scans from bag (shared pre-processing for all three runs)
# ===========================================================================

def load_scans(n_max: int):
    """Read the first n_max processed scans from the bag, return list of
    (origin_odom, pts_odom) after all standard pre-processing."""
    print(f"Loading first {n_max} scans from {BAG_PATH.name} ...")
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    scans  = []
    x_all, y_all = [], []

    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns    = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        times, trans, rots = bog.load_trajectory(reader, tf_conns)

        i_msg = 0
        for conn, ts, raw in reader.messages(connections=lidar_conns):
            if i_msg % SCAN_STRIDE != 0:
                i_msg += 1
                continue
            if len(scans) >= n_max:
                break
            i_msg += 1

            msg = reader.deserialize(raw, conn.msgtype)
            p_bf, r_bf = bog.pose_at(times, trans, rots, ts)
            origin_odom = p_bf + r_bf @ BASE_FOOTPRINT_TO_RSLIDAR

            pts = bog.decode_pointcloud(msg)[::POINT_STRIDE]
            if len(pts) == 0:
                continue

            pts_odom = pts @ r_bf.T + origin_odom
            rng = np.linalg.norm(pts_odom - origin_odom, axis=1)
            pts_odom = pts_odom[rng < MAX_RANGE]
            keep = (pts_odom[:, 2] > HEIGHT_MIN) & (pts_odom[:, 2] < HEIGHT_MAX)
            pts_odom = pts_odom[keep]
            if len(pts_odom) == 0:
                continue

            scans.append((origin_odom, pts_odom))
            x_all.append(origin_odom[0])
            y_all.append(origin_odom[1])

    pad   = MAX_RANGE + 1.0
    x_min = min(x_all) - pad
    y_min = min(y_all) - pad
    x_max = max(x_all) + pad
    y_max = max(y_all) + pad

    grid_x = int(np.ceil((x_max - x_min) / RESOLUTION)) + 1
    grid_y = int(np.ceil((y_max - y_min) / RESOLUTION)) + 1
    print(f"  Grid: {grid_y} × {grid_x} × {N_LAYERS}  "
          f"origin: ({x_min:.1f}, {y_min:.1f})")
    return scans, x_min, y_min, grid_x, grid_y


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 65)
    print(f"BENCHMARK  —  first {N_SCANS} scans")
    print(f"(SCAN_STRIDE={SCAN_STRIDE}, POINT_STRIDE={POINT_STRIDE}, "
          f"RES={RESOLUTION} m, MAX_RANGE={MAX_RANGE} m)")
    print("=" * 65)

    scans, x_min, y_min, grid_x, grid_y = load_scans(N_SCANS)
    actual_n = len(scans)
    print(f"  Loaded {actual_n} scans.\n")

    results = {}

    # ---- V1 dense --------------------------------------------------------
    print("[1/3] Running V1 Dense ...")
    tracemalloc.start()
    t_total = time.perf_counter()
    t_ms, occ, _ = run_dense(scans, x_min, y_min, grid_x, grid_y)
    elapsed = time.perf_counter() - t_total
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    results["V1 Dense"] = {
        "avg_ms":    round(np.mean(t_ms), 1),
        "median_ms": round(float(np.median(t_ms)), 1),
        "p95_ms":    round(float(np.percentile(t_ms, 95)), 1),
        "total_s":   round(elapsed, 1),
        "peak_mb":   round(peak / 1e6, 1),
        "occ":       occ,
    }
    print(f"  done — {results['V1 Dense']['avg_ms']} ms/scan  "
          f"{results['V1 Dense']['peak_mb']} MB peak")

    # ---- V1 sparse -------------------------------------------------------
    print("[2/3] Running V1 Sparse ...")
    tracemalloc.start()
    t_total = time.perf_counter()
    t_ms, occ, _, _ = run_sparse(scans, x_min, y_min, grid_x, grid_y)
    elapsed = time.perf_counter() - t_total
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    results["V1 Sparse"] = {
        "avg_ms":    round(np.mean(t_ms), 1),
        "median_ms": round(float(np.median(t_ms)), 1),
        "p95_ms":    round(float(np.percentile(t_ms, 95)), 1),
        "total_s":   round(elapsed, 1),
        "peak_mb":   round(peak / 1e6, 1),
        "occ":       occ,
    }
    print(f"  done — {results['V1 Sparse']['avg_ms']} ms/scan  "
          f"{results['V1 Sparse']['peak_mb']} MB peak")

    # ---- V2 proposed -----------------------------------------------------
    print("[3/3] Running V2 Proposed (Sliding Window + Hash + Numba) ...")
    tracemalloc.start()
    t_total = time.perf_counter()
    t_ms, occ, _ = run_v2(scans, x_min, y_min)
    elapsed = time.perf_counter() - t_total
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    results["V2 Proposed"] = {
        "avg_ms":    round(np.mean(t_ms), 1),
        "median_ms": round(float(np.median(t_ms)), 1),
        "p95_ms":    round(float(np.percentile(t_ms, 95)), 1),
        "total_s":   round(elapsed, 1),
        "peak_mb":   round(peak / 1e6, 1),
        "occ":       occ,
    }
    print(f"  done — {results['V2 Proposed']['avg_ms']} ms/scan  "
          f"{results['V2 Proposed']['peak_mb']} MB peak")

    # ---- Print table -------------------------------------------------------
    print()
    print("=" * 65)
    print("RESULTS")
    print("=" * 65)
    hdr = f"{'Metric':<30} {'V1 Dense':>12} {'V1 Sparse':>12} {'V2 Proposed':>12}"
    print(hdr)
    print("-" * 65)
    rows = [
        ("Avg ms/scan",    "avg_ms"),
        ("Median ms/scan", "median_ms"),
        ("P95 ms/scan",    "p95_ms"),
        ("Total s",        "total_s"),
        ("Peak RAM MB",    "peak_mb"),
        ("Occupied voxels","occ"),
    ]
    for label, key in rows:
        vals_str = [str(results[impl][key]) for impl in
                    ["V1 Dense", "V1 Sparse", "V2 Proposed"]]
        print(f"{label:<30} {vals_str[0]:>12} {vals_str[1]:>12} {vals_str[2]:>12}")

    # Speedup relative to V1 Dense
    print("-" * 65)
    base_avg = results["V1 Dense"]["avg_ms"]
    v2_avg   = results["V2 Proposed"]["avg_ms"]
    if v2_avg > 0:
        speedup = round(base_avg / v2_avg, 1)
        print(f"  V2 speedup vs V1 Dense:  {speedup}×  "
              f"({base_avg} → {v2_avg} ms/scan)")
    realtime = v2_avg < 100
    print(f"  Real-time capable (< 100 ms/scan @ 10 Hz): {'YES ✓' if realtime else 'NO ✗'}")
    print("=" * 65)

    # ---- Save as text report -----------------------------------------------
    out_path = PROJECT_ROOT / "reports" / "benchmark_v2.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(f"V2 Benchmark Report — {actual_n} scans\n")
        f.write(f"{'='*50}\n")
        f.write(f"{'Metric':<30} {'V1 Dense':>12} {'V1 Sparse':>12} {'V2 Proposed':>12}\n")
        f.write(f"{'-'*65}\n")
        for label, key in rows:
            vals_str = [str(results[impl][key]) for impl in
                        ["V1 Dense", "V1 Sparse", "V2 Proposed"]]
            f.write(f"{label:<30} {vals_str[0]:>12} {vals_str[1]:>12} {vals_str[2]:>12}\n")
        if v2_avg > 0:
            f.write(f"\nV2 speedup vs V1 Dense: {speedup}x\n")
        f.write(f"Real-time capable: {'YES' if realtime else 'NO'}\n")
    print(f"\nReport saved → {out_path}")


if __name__ == "__main__":
    main()
