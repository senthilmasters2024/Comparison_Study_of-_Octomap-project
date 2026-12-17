"""
Full Python Pipeline Runner with Timing
========================================
Runs both Python occupancy-grid implementations (dense + sparse) against the
same ROS2 bag and records per-scan timings, memory peaks, and final stats to
outputs/pipeline_timing.json for use by compare_all_implementations.py.

Usage (from project root, PowerShell):
    $env:BAG_PATH = "E:\\my_thesis_run"
    python src/run_full_pipeline.py

Both pipelines share the same preprocessing (bag reading, TF trajectory,
point decoding, self-hit filter, height-band cut) via build_occupancy_grid.py.
"""
import os
import sys
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_typestore, Stores

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import build_occupancy_grid as bog
import sparse_occupancy_grid as sog

OUT_DIR = bog.OUT_DIR
TIMING_FILE = OUT_DIR / "pipeline_timing.json"


# ---------------------------------------------------------------------------
# Dense grid pipeline (mirrored from build_occupancy_grid.main() with timing)
# ---------------------------------------------------------------------------

def run_dense(typestore):
    print("\n" + "="*70)
    print("DENSE GRID PIPELINE (build_occupancy_grid.py logic)")
    print("="*70)
    t_start = time.perf_counter()
    tracemalloc.start()

    with AnyReader([bog.BAG_PATH], default_typestore=typestore) as reader:
        tf_conns = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        print("Loading trajectory from /tf ...")
        times, trans, rots = bog.load_trajectory(reader, tf_conns)
        print(f"  {len(times)} odom->base_footprint poses")

        pad = bog.MAX_RANGE + 1.0
        x_min = trans[:, 0].min() - pad
        x_max = trans[:, 0].max() + pad
        y_min = trans[:, 1].min() - pad
        y_max = trans[:, 1].max() + pad
        n_rows = int(np.ceil((y_max - y_min) / bog.RESOLUTION))
        n_cols = int(np.ceil((x_max - x_min) / bog.RESOLUTION))
        n_layers = bog.N_LAYERS
        print(f"Grid: {n_rows} x {n_cols} x {n_layers} voxels, "
              f"resolution={bog.RESOLUTION}m xy / {bog.Z_RESOLUTION}m z")

        log_odds = np.zeros((n_rows, n_cols, n_layers), dtype=np.float32)
        observed = np.zeros((n_rows, n_cols, n_layers), dtype=bool)
        grid_alloc_mb = (log_odds.nbytes + observed.nbytes) / 1e6
        print(f"Grid allocated: {grid_alloc_mb:.1f} MB (log_odds={log_odds.nbytes/1e6:.1f}MB + observed={observed.nbytes/1e6:.1f}MB)")

        def world_to_voxel(x, y, z):
            col = ((x - x_min) / bog.RESOLUTION).astype(np.int64)
            row = ((y - y_min) / bog.RESOLUTION).astype(np.int64)
            layer = ((z - bog.HEIGHT_MIN) / bog.Z_RESOLUTION).astype(np.int64)
            return row, col, layer

        n_total = sum(c.msgcount for c in lidar_conns)
        n_processed = 0
        t_scan_start = time.perf_counter()
        scan_times = []

        for i, (conn, ts, raw) in enumerate(reader.messages(connections=lidar_conns)):
            if (i % bog.SCAN_STRIDE) != 0:
                continue
            msg = reader.deserialize(raw, conn.msgtype)
            t0 = time.perf_counter()

            p_bf, r_bf = bog.pose_at(times, trans, rots, ts)
            origin_odom = p_bf + r_bf @ bog.BASE_FOOTPRINT_TO_RSLIDAR

            pts_rslidar = bog.decode_pointcloud(msg)[::bog.POINT_STRIDE]
            if len(pts_rslidar) == 0:
                n_processed += 1
                continue
            pts_odom = pts_rslidar @ r_bf.T + origin_odom

            rng = np.linalg.norm(pts_odom - origin_odom, axis=1)
            pts_odom = pts_odom[rng < bog.MAX_RANGE]
            keep = (pts_odom[:, 2] > bog.HEIGHT_MIN) & (pts_odom[:, 2] < bog.HEIGHT_MAX)
            pts_odom = pts_odom[keep]
            if len(pts_odom) == 0:
                n_processed += 1
                continue

            o_row, o_col, o_layer = world_to_voxel(
                np.array([origin_odom[0]]), np.array([origin_odom[1]]), np.array([origin_odom[2]])
            )
            o_row = int(o_row[0]); o_col = int(o_col[0])
            o_layer = int(np.clip(o_layer[0], 0, n_layers - 1))
            e_rows, e_cols, e_layers = world_to_voxel(pts_odom[:, 0], pts_odom[:, 1], pts_odom[:, 2])
            endpoints_rcz = np.stack([e_rows, e_cols, e_layers], axis=1)

            fr, fc, fz = bog.raycast_free_voxels_3d((o_row, o_col, o_layer), endpoints_rcz, log_odds.shape)
            if len(fr):
                np.add.at(log_odds, (fr, fc, fz), bog.L_FREE)
                observed[fr, fc, fz] = True

            in_bounds = (
                (e_rows >= 0) & (e_rows < n_rows) &
                (e_cols >= 0) & (e_cols < n_cols) &
                (e_layers >= 0) & (e_layers < n_layers)
            )
            er, ec, ez = e_rows[in_bounds], e_cols[in_bounds], e_layers[in_bounds]
            np.add.at(log_odds, (er, ec, ez), bog.L_OCC)
            observed[er, ec, ez] = True
            np.clip(log_odds, bog.L_MIN, bog.L_MAX, out=log_odds)

            scan_times.append(time.perf_counter() - t0)
            n_processed += 1
            if n_processed % 100 == 0:
                elapsed = time.perf_counter() - t_scan_start
                avg_s = np.mean(scan_times[-100:])
                remaining = (n_total // bog.SCAN_STRIDE - n_processed) * avg_s
                print(f"  [dense] {n_processed}/{n_total // bog.SCAN_STRIDE} scans "
                      f"| avg {avg_s*1000:.1f}ms/scan | elapsed {elapsed:.0f}s "
                      f"| ETA ~{remaining:.0f}s")

    t_end = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    state = np.full(log_odds.shape, 2, dtype=np.uint8)
    state[observed & (log_odds < 0)] = 0
    state[observed & (log_odds > 0)] = 1
    n_occ = int((state == 1).sum())
    n_free = int((state == 0).sum())
    n_unk = int((state == 2).sum())
    n_total_vox = n_rows * n_cols * n_layers

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save checkpoint
    ckpt_path = OUT_DIR / "checkpoint.npz"
    np.savez(ckpt_path, log_odds=log_odds, observed=observed,
             n_rows=n_rows, n_cols=n_cols, n_layers=n_layers,
             x_min=x_min, y_min=y_min, last_end_idx=n_total, n_total=n_total)

    # Save log-odds
    np.save(OUT_DIR / "occupancy_log_odds.npy", log_odds)

    # Save text grid
    bog.write_text_grid(OUT_DIR / "occupancy_grid.txt", state)

    ckpt_size_mb = ckpt_path.stat().st_size / 1e6
    grid_txt_size_mb = (OUT_DIR / "occupancy_grid.txt").stat().st_size / 1e6
    npy_size_mb = (OUT_DIR / "occupancy_log_odds.npy").stat().st_size / 1e6

    result = {
        "implementation": "python_dense",
        "resolution_m": bog.RESOLUTION,
        "z_resolution_m": bog.Z_RESOLUTION,
        "height_band_m": [bog.HEIGHT_MIN, bog.HEIGHT_MAX],
        "scan_stride": bog.SCAN_STRIDE,
        "point_stride": bog.POINT_STRIDE,
        "max_range_m": bog.MAX_RANGE,
        "scans_processed": n_processed,
        "total_scans_in_bag": n_total,
        "grid_shape": [n_rows, n_cols, n_layers],
        "occupied_voxels": n_occ,
        "free_voxels": n_free,
        "unknown_voxels": n_unk,
        "total_voxels": n_total_vox,
        "coverage_pct": round(100.0 * (n_occ + n_free) / n_total_vox, 2),
        "occupied_pct_of_observed": round(100.0 * n_occ / max(n_occ + n_free, 1), 2),
        "timing_total_s": round(t_end - t_start, 2),
        "timing_per_scan_ms_avg": round(float(np.mean(scan_times)) * 1000, 2) if scan_times else 0,
        "timing_per_scan_ms_median": round(float(np.median(scan_times)) * 1000, 2) if scan_times else 0,
        "memory_grid_mb": round(grid_alloc_mb, 2),
        "memory_peak_process_mb": round(peak_mem / 1e6, 2),
        "storage_checkpoint_npz_mb": round(ckpt_size_mb, 2),
        "storage_log_odds_npy_mb": round(npy_size_mb, 2),
        "storage_grid_txt_mb": round(grid_txt_size_mb, 2),
        "map_extent_m": {
            "x": round(x_max - x_min, 2),
            "y": round(y_max - y_min, 2),
            "z": round(bog.HEIGHT_MAX - bog.HEIGHT_MIN, 2),
        },
    }

    print(f"\n[DENSE DONE] {n_processed} scans in {t_end-t_start:.1f}s")
    print(f"  occupied={n_occ:,}  free={n_free:,}  unknown={n_unk:,}  coverage={result['coverage_pct']}%")
    print(f"  checkpoint: {ckpt_size_mb:.1f}MB  npy: {npy_size_mb:.1f}MB  txt: {grid_txt_size_mb:.1f}MB")
    return result


# ---------------------------------------------------------------------------
# Sparse grid pipeline (mirrored from sparse_occupancy_grid.main() with timing)
# ---------------------------------------------------------------------------

def run_sparse(typestore):
    print("\n" + "="*70)
    print("SPARSE GRID PIPELINE (sparse_occupancy_grid.py logic)")
    print("="*70)
    t_start = time.perf_counter()
    tracemalloc.start()

    with AnyReader([bog.BAG_PATH], default_typestore=typestore) as reader:
        tf_conns = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        print("Loading trajectory from /tf ...")
        times, trans, rots = bog.load_trajectory(reader, tf_conns)

        pad = bog.MAX_RANGE + 1.0
        x_min = trans[:, 0].min() - pad
        y_min = trans[:, 1].min() - pad
        n_rows_bound = int(np.ceil((trans[:, 0].max() + pad - x_min) / bog.RESOLUTION))
        n_cols_bound = int(np.ceil((trans[:, 1].max() + pad - y_min) / bog.RESOLUTION))
        print(f"Coordinate reference (no allocation): x_min={x_min:.2f} y_min={y_min:.2f}")

        def world_to_voxel(x, y, z):
            col = ((x - x_min) / bog.RESOLUTION).astype(np.int64)
            row = ((y - y_min) / bog.RESOLUTION).astype(np.int64)
            layer = ((z - bog.HEIGHT_MIN) / bog.Z_RESOLUTION).astype(np.int64)
            return row, col, layer

        n_total = sum(c.msgcount for c in lidar_conns)
        sparse_keys = np.array([], dtype=np.int64)
        sparse_vals = np.array([], dtype=np.float32)
        n_processed = 0
        t_scan_start = time.perf_counter()
        scan_times = []

        for i, (conn, ts, raw) in enumerate(reader.messages(connections=lidar_conns)):
            if (i % bog.SCAN_STRIDE) != 0:
                continue
            msg = reader.deserialize(raw, conn.msgtype)
            t0 = time.perf_counter()

            p_bf, r_bf = bog.pose_at(times, trans, rots, ts)
            origin_odom = p_bf + r_bf @ bog.BASE_FOOTPRINT_TO_RSLIDAR

            pts_rslidar = bog.decode_pointcloud(msg)[::bog.POINT_STRIDE]
            if len(pts_rslidar) == 0:
                n_processed += 1
                continue
            pts_odom = pts_rslidar @ r_bf.T + origin_odom

            rng = np.linalg.norm(pts_odom - origin_odom, axis=1)
            pts_odom = pts_odom[rng < bog.MAX_RANGE]
            keep = (pts_odom[:, 2] > bog.HEIGHT_MIN) & (pts_odom[:, 2] < bog.HEIGHT_MAX)
            pts_odom = pts_odom[keep]
            if len(pts_odom) == 0:
                n_processed += 1
                continue

            o_row, o_col, o_layer = world_to_voxel(
                np.array([origin_odom[0]]), np.array([origin_odom[1]]), np.array([origin_odom[2]])
            )
            o_row = int(o_row[0]); o_col = int(o_col[0])
            o_layer = int(np.clip(o_layer[0], 0, bog.N_LAYERS - 1))
            e_rows, e_cols, e_layers = world_to_voxel(pts_odom[:, 0], pts_odom[:, 1], pts_odom[:, 2])
            endpoints_rcz = np.stack([e_rows, e_cols, e_layers], axis=1)

            fr, fc, fz = bog.raycast_free_voxels_3d((o_row, o_col, o_layer), endpoints_rcz,
                                                      (n_rows_bound, n_cols_bound, bog.N_LAYERS))
            in_bounds = (
                (e_rows >= 0) & (e_rows < n_rows_bound) &
                (e_cols >= 0) & (e_cols < n_cols_bound) &
                (e_layers >= 0) & (e_layers < bog.N_LAYERS)
            )
            er, ec, ez = e_rows[in_bounds], e_cols[in_bounds], e_layers[in_bounds]

            frame_keys = np.concatenate([sog.pack_keys(fr, fc, fz), sog.pack_keys(er, ec, ez)])
            frame_deltas = np.concatenate([
                np.full(len(fr), bog.L_FREE, dtype=np.float32),
                np.full(len(er), bog.L_OCC, dtype=np.float32),
            ])
            sparse_keys, sparse_vals = sog.merge_into_sparse(sparse_keys, sparse_vals,
                                                               frame_keys, frame_deltas)

            scan_times.append(time.perf_counter() - t0)
            n_processed += 1
            if n_processed % 100 == 0:
                elapsed = time.perf_counter() - t_scan_start
                avg_s = np.mean(scan_times[-100:])
                remaining = (n_total // bog.SCAN_STRIDE - n_processed) * avg_s
                actual_mb = (sparse_keys.nbytes + sparse_vals.nbytes) / 1e6
                print(f"  [sparse] {n_processed}/{n_total // bog.SCAN_STRIDE} scans "
                      f"| {len(sparse_keys):,} entries ({actual_mb:.1f}MB) "
                      f"| avg {avg_s*1000:.1f}ms/scan | ETA ~{remaining:.0f}s")

    t_end = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    n_occ = int((sparse_vals > 0).sum())
    n_free = int((sparse_vals < 0).sum())
    actual_mb = (sparse_keys.nbytes + sparse_vals.nbytes) / 1e6

    ckpt_path = OUT_DIR / "sparse_checkpoint.npz"
    np.savez(ckpt_path, keys=sparse_keys, vals=sparse_vals,
             x_min=x_min, y_min=y_min,
             n_rows_bound=n_rows_bound, n_cols_bound=n_cols_bound,
             last_end_idx=n_total, n_total=n_total)
    ckpt_size_mb = ckpt_path.stat().st_size / 1e6

    result = {
        "implementation": "python_sparse",
        "resolution_m": bog.RESOLUTION,
        "z_resolution_m": bog.Z_RESOLUTION,
        "height_band_m": [bog.HEIGHT_MIN, bog.HEIGHT_MAX],
        "scan_stride": bog.SCAN_STRIDE,
        "point_stride": bog.POINT_STRIDE,
        "max_range_m": bog.MAX_RANGE,
        "scans_processed": n_processed,
        "total_scans_in_bag": n_total,
        "touched_voxels": len(sparse_keys),
        "occupied_voxels": n_occ,
        "free_voxels": n_free,
        "timing_total_s": round(t_end - t_start, 2),
        "timing_per_scan_ms_avg": round(float(np.mean(scan_times)) * 1000, 2) if scan_times else 0,
        "timing_per_scan_ms_median": round(float(np.median(scan_times)) * 1000, 2) if scan_times else 0,
        "memory_in_use_mb": round(actual_mb, 2),
        "memory_peak_process_mb": round(peak_mem / 1e6, 2),
        "storage_checkpoint_npz_mb": round(ckpt_size_mb, 2),
    }

    print(f"\n[SPARSE DONE] {n_processed} scans in {t_end-t_start:.1f}s")
    print(f"  touched={len(sparse_keys):,}  occupied={n_occ:,}  free={n_free:,}")
    print(f"  in-use memory: {actual_mb:.2f}MB  checkpoint: {ckpt_size_mb:.1f}MB")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Full Python Occupancy-Grid Pipeline Runner")
    print(f"Bag:    {bog.BAG_PATH}")
    print(f"Output: {OUT_DIR}")
    print(f"Resolution: {bog.RESOLUTION}m xy / {bog.Z_RESOLUTION}m z")
    print(f"Height band: {bog.HEIGHT_MIN}–{bog.HEIGHT_MAX}m")
    print(f"Subsampling: every {bog.SCAN_STRIDE}nd scan, every {bog.POINT_STRIDE}rd point")

    typestore = get_typestore(Stores.ROS2_HUMBLE)

    t0 = time.perf_counter()
    dense_result = run_dense(typestore)
    sparse_result = run_sparse(typestore)
    total_s = time.perf_counter() - t0

    print(f"\n{'='*70}")
    print(f"BOTH PIPELINES COMPLETE in {total_s:.1f}s total")
    print(f"{'='*70}")

    timing = {
        "run_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bag_path": str(bog.BAG_PATH),
        "dense": dense_result,
        "sparse": sparse_result,
        "total_wall_s": round(total_s, 2),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(TIMING_FILE, "w") as f:
        json.dump(timing, f, indent=2)
    print(f"Saved timing/stats: {TIMING_FILE}")
    print(f"\nRun next: python src/compare_all_implementations.py")


if __name__ == "__main__":
    main()
