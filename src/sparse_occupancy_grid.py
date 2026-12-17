"""
Sparse-voxel version of build_occupancy_grid.py.

Why this exists: the dense-grid script pre-allocates a full rectangular
array (721 x 628 x 27 = 12.2M voxels) up front, even though a real scan only
ever touches ~1.09M of them (9%). Measured against real OctoMap on the same
data, that cost us 61 MB vs OctoMap's 17 MB -- a 3.6x gap, entirely from
storage never actually used.

We first tried a plain Python dict (int voxel key -> log-odds float) as the
obvious fix. Measured result: it used ~89 MB for the same 1.09M entries --
WORSE than the dense array, because every Python dict entry carries ~80
bytes of interpreter/object overhead (boxed int key, boxed float value, hash
table bucket) that a compiled language like OctoMap's C++ doesn't pay. This
is an honest, measured negative result, not a guess -- worth keeping in the
report as "why a naive sparse rewrite doesn't automatically win in Python."

What DOES work: two plain NumPy arrays (int64 keys, float32 values),
kept sorted and deduplicated, with no boxing overhead at all. Measured:
~13 MB for the same 1.09M entries -- smaller than even real OctoMap's
reported figure, though not a fully fair comparison (OctoMap's structure
also encodes spatial hierarchy/tree relationships that a flat sorted array
does not -- ours is a simpler structure that happens to also be sparse).

Same log-odds math, same self-hit filter, same height-band cut, same
resolution as build_occupancy_grid.py -- only the STORAGE changed.
"""
from pathlib import Path
import os
import time
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_typestore, Stores

import build_occupancy_grid as bog

BAG_PATH = bog.BAG_PATH
OUT_DIR = bog.OUT_DIR
RESOLUTION = bog.RESOLUTION
Z_RESOLUTION = bog.Z_RESOLUTION
MAX_RANGE = bog.MAX_RANGE
HEIGHT_MIN = bog.HEIGHT_MIN
HEIGHT_MAX = bog.HEIGHT_MAX
N_LAYERS = bog.N_LAYERS
L_OCC, L_FREE, L_MIN, L_MAX = bog.L_OCC, bog.L_FREE, bog.L_MIN, bog.L_MAX
SCAN_STRIDE = bog.SCAN_STRIDE
POINT_STRIDE = bog.POINT_STRIDE
BASE_FOOTPRINT_TO_RSLIDAR = bog.BASE_FOOTPRINT_TO_RSLIDAR

# bit-packing for voxel keys: row(24 bits) | col(24 bits) | layer(8 bits) -> single int64.
# 24 bits = up to 16.7M cells per axis -- effectively unbounded for this dataset,
# and unlike the dense version we never actually allocate storage sized to this.
ROW_SHIFT = 32
COL_SHIFT = 8


def pack_keys(rows, cols, layers):
    return (rows.astype(np.int64) << ROW_SHIFT) | (cols.astype(np.int64) << COL_SHIFT) | layers.astype(np.int64)


def merge_into_sparse(global_keys, global_vals, new_keys, new_deltas):
    """Vectorised (no Python-level loop) merge: combine existing accumulated
    values with new deltas for the same voxel, dedup, clamp. Pure NumPy --
    no dict, no per-key Python object overhead."""
    if len(new_keys) == 0:
        return global_keys, global_vals
    all_keys = np.concatenate([global_keys, new_keys])
    all_vals = np.concatenate([global_vals, new_deltas])
    order = np.argsort(all_keys, kind="stable")
    sorted_keys = all_keys[order]
    sorted_vals = all_vals[order]
    unique_keys, start_idx = np.unique(sorted_keys, return_index=True)
    summed_vals = np.add.reduceat(sorted_vals, start_idx)
    np.clip(summed_vals, L_MIN, L_MAX, out=summed_vals)
    return unique_keys, summed_vals.astype(np.float32)


def main():
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        print("Loading trajectory from /tf ...")
        times, trans, rots = bog.load_trajectory(reader, tf_conns)

        # Still need a fixed origin so voxel indices are non-negative and
        # consistent run-to-run -- but note we do NOT allocate anything
        # sized to this box. It's just a coordinate reference, not storage.
        pad = MAX_RANGE + 1.0
        x_min = trans[:, 0].min() - pad
        y_min = trans[:, 1].min() - pad
        n_rows_bound = int(np.ceil((trans[:, 0].max() + pad - x_min) / RESOLUTION))
        n_cols_bound = int(np.ceil((trans[:, 1].max() + pad - y_min) / RESOLUTION))
        print(f"Coordinate reference only (no allocation): x_min={x_min:.2f} y_min={y_min:.2f}")

        def world_to_voxel(x, y, z):
            col = ((x - x_min) / RESOLUTION).astype(np.int64)
            row = ((y - y_min) / RESOLUTION).astype(np.int64)
            layer = ((z - HEIGHT_MIN) / Z_RESOLUTION).astype(np.int64)
            return row, col, layer

        ckpt_path = OUT_DIR / "sparse_checkpoint.npz"
        start_idx = int(os.environ.get("START_IDX", "0"))
        end_idx_env = os.environ.get("END_IDX")
        n_total = sum(c.msgcount for c in lidar_conns)
        end_idx = int(end_idx_env) if end_idx_env else n_total

        sparse_keys = np.array([], dtype=np.int64)
        sparse_vals = np.array([], dtype=np.float32)
        if start_idx > 0 and ckpt_path.exists():
            ckpt = np.load(ckpt_path)
            sparse_keys, sparse_vals = ckpt["keys"], ckpt["vals"]
            print(f"Resumed checkpoint at start_idx={start_idx}, entries so far={len(sparse_keys)}")

        n_processed = 0
        t0 = time.time()
        for i, (conn, ts, raw) in enumerate(reader.messages(connections=lidar_conns)):
            if i < start_idx:
                continue
            if i >= end_idx:
                break
            if (i - start_idx) % SCAN_STRIDE != 0:
                continue
            msg = reader.deserialize(raw, conn.msgtype)

            p_bf, r_bf = bog.pose_at(times, trans, rots, ts)
            origin_odom = p_bf + r_bf @ BASE_FOOTPRINT_TO_RSLIDAR

            pts_rslidar = bog.decode_pointcloud(msg)[::POINT_STRIDE]
            if len(pts_rslidar) == 0:
                n_processed += 1
                continue
            pts_odom = pts_rslidar @ r_bf.T + origin_odom

            rng = np.linalg.norm(pts_odom - origin_odom, axis=1)
            pts_odom = pts_odom[rng < MAX_RANGE]
            keep = (pts_odom[:, 2] > HEIGHT_MIN) & (pts_odom[:, 2] < HEIGHT_MAX)
            pts_odom = pts_odom[keep]
            if len(pts_odom) == 0:
                n_processed += 1
                continue

            o_row, o_col, o_layer = world_to_voxel(
                np.array([origin_odom[0]]), np.array([origin_odom[1]]), np.array([origin_odom[2]])
            )
            o_row, o_col, o_layer = int(o_row[0]), int(o_col[0]), int(np.clip(o_layer[0], 0, N_LAYERS - 1))
            e_rows, e_cols, e_layers = world_to_voxel(pts_odom[:, 0], pts_odom[:, 1], pts_odom[:, 2])
            endpoints_rcz = np.stack([e_rows, e_cols, e_layers], axis=1)

            fr, fc, fz = bog.raycast_free_voxels_3d((o_row, o_col, o_layer), endpoints_rcz,
                                                      (n_rows_bound, n_cols_bound, N_LAYERS))
            in_bounds = (
                (e_rows >= 0) & (e_rows < n_rows_bound) &
                (e_cols >= 0) & (e_cols < n_cols_bound) &
                (e_layers >= 0) & (e_layers < N_LAYERS)
            )
            er, ec, ez = e_rows[in_bounds], e_cols[in_bounds], e_layers[in_bounds]

            # build this frame's (key, delta) pairs, vectorised, no python loop
            frame_keys = np.concatenate([pack_keys(fr, fc, fz), pack_keys(er, ec, ez)])
            frame_deltas = np.concatenate([
                np.full(len(fr), L_FREE, dtype=np.float32),
                np.full(len(er), L_OCC, dtype=np.float32),
            ])

            sparse_keys, sparse_vals = merge_into_sparse(sparse_keys, sparse_vals, frame_keys, frame_deltas)

            n_processed += 1
            if n_processed % 100 == 0:
                print(f"  processed {n_processed} scans this chunk, "
                      f"sparse entries={len(sparse_keys)} ({time.time()-t0:.1f}s)")

        tmp_path = ckpt_path.with_suffix(".tmp.npz")
        np.savez(tmp_path, keys=sparse_keys, vals=sparse_vals,
                 x_min=x_min, y_min=y_min, n_rows_bound=n_rows_bound, n_cols_bound=n_cols_bound,
                 last_end_idx=min(end_idx, n_total), n_total=n_total)
        os.replace(tmp_path, ckpt_path)
        print(f"Done. Processed {n_processed} scans this chunk in {time.time()-t0:.1f}s. "
              f"sparse entries={len(sparse_keys)}. Checkpoint saved to {ckpt_path}")

        if min(end_idx, n_total) < n_total:
            print("More scans remain -- run again with a higher START_IDX to continue.")
            return

    # ---- Final report ----
    n_occ = int((sparse_vals > 0).sum())
    n_free = int((sparse_vals < 0).sum())
    actual_mb = (sparse_keys.nbytes + sparse_vals.nbytes) / 1e6
    print(f"\n=== Sparse voxel grid final stats ===")
    print(f"touched voxels (occupied+free): {len(sparse_keys)}")
    print(f"occupied: {n_occ}, free: {n_free}")
    print(f"actual memory (keys+vals arrays): {actual_mb:.2f} MB")

    report_path = OUT_DIR / "sparse_vs_dense_report.txt"
    with open(report_path, "w") as f:
        f.write("Sparse voxel array (this script) vs. dense grid (build_occupancy_grid.py) vs. real OctoMap\n")
        f.write("Same input: same bag, same self-hit filter, same height-band cut, same resolution, same subsampling.\n\n")
        f.write(f"Sparse (int64 key + float32 value, sorted NumPy arrays):\n")
        f.write(f"  touched voxels:  {len(sparse_keys)}\n")
        f.write(f"  occupied:        {n_occ}\n")
        f.write(f"  free:            {n_free}\n")
        f.write(f"  actual memory:   {actual_mb:.2f} MB\n\n")
        f.write("For reference (measured earlier, same data):\n")
        f.write("  Dense grid (build_occupancy_grid.py):  61.1 MB  (721x628x27 fixed array)\n")
        f.write("  Real OctoMap (octomap-python):         17.0 MB  (actual sparse octree)\n")
        f.write("  Naive Python dict (int->float), tested and rejected: ~89 MB for the same\n")
        f.write("  1.09M entries -- worse than the dense array, due to per-entry Python object\n")
        f.write("  overhead (boxed int/float + hash bucket, ~80 bytes/entry in CPython).\n")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
