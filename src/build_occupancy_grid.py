"""
3D Occupancy Grid Mapping from 3D LiDAR Data (Z-axis cut to a thin band)
=========================================================================
Implements the log-odds Bayesian occupancy update described in:
  Hornung, A., Wurm, K.M., Bennewitz, M., Stachniss, C., Burgard, W. (2013)
  "OctoMap: An Efficient Probabilistic 3D Mapping Framework Based on Octrees"
  Autonomous Robots, 34(3), 189-206.

IMPORTANT: this is NOT a 3D-to-2D projection. The output map keeps all three
axes (x, y, z) -- it is a genuine 3D voxel grid. What gets reduced is the
*range* of the Z-axis we bother to map: rather than voxelising floor-to-
ceiling, we cut the cloud down to a thin band near the floor (excluding the
ceiling), because that is enough to tell where the walls/obstacles are for an
indoor scene. The data is CUT, not PROJECTED -- points outside the band are
simply dropped, never summed/flattened into a 2D cell.

Update rule (per voxel, log-odds L, 0 = unobserved / unknown prior):
  - For every LiDAR beam: voxels along the ray are decremented (free),
    the beam endpoint voxel is incremented (occupied).
  - Log-odds are clamped to [L_MIN, L_MAX] after every scan, exactly as
    OctoMap clamps its voxel log-odds (default clamping thresholds
    correspond to p=0.1192 and p=0.971).
  - Final classification: L > 0 -> Occupied (1), L < 0 -> Free (0),
    L == 0 AND never observed -> Unknown (2).

Input: a ROS2 bag (sqlite3 .db3) containing:
  /rslidar_points  sensor_msgs/msg/PointCloud2   (RoboSense-style 16-ch LiDAR)
  /tf, /tf_static  tf2_msgs/msg/TFMessage        (odom -> base_footprint -> ... -> rslidar)

Output: a raw text grid (0/1/2 per voxel, one block per Z-layer) -- no image
library required to produce or read it -- plus the raw log-odds saved as
.npy for further (optional) analysis/evaluation.
"""

from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_typestore, Stores

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
import os
# Defaults assume the project layout in this repo: the script lives in src/,
# the bag (metadata.yaml + the .db3 file) lives in ../data/, and outputs are
# written to ../outputs/. Override with env vars if your data lives elsewhere,
# e.g. (PowerShell):  $env:BAG_PATH="C:\path\to\bagfolder"; python src\build_occupancy_grid.py
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
BAG_PATH = Path(os.environ.get("BAG_PATH", r"E:\my_thesis_run"))  # folder containing metadata.yaml + .db3
OUT_DIR = Path(os.environ.get("OUT_DIR", str(PROJECT_ROOT / "outputs")))    # where outputs are written

# START_IDX/END_IDX only matter if you want to process the bag in chunks (e.g. on a
# machine with very little RAM/time). Leave unset to process the whole bag in one run.

RESOLUTION = 0.05          # metres per voxel, X/Y
Z_RESOLUTION = 0.05        # metres per voxel, Z (isotropic voxels, same as OctoMap)
MAX_RANGE = 12.0           # clip beams beyond this range (metres) - rejects stray reflections

# The Z-axis "cut": we only keep this thin band near the floor (metres above
# ground). This is a FRACTION of the full room height, not a projection --
# points outside the band are dropped before voxelisation, everything else
# stays fully 3D (x, y, AND z).
HEIGHT_MIN = 0.05
HEIGHT_MAX = 1.40
N_LAYERS = int(np.ceil((HEIGHT_MAX - HEIGHT_MIN) / Z_RESOLUTION))

# Log-odds parameters (matching OctoMap's defaults: probHit=0.7, probMiss=0.4,
# clampingThresMin=0.1192, clampingThresMax=0.971)
L_OCC = np.log(0.7 / 0.3)      # ~ +0.847
L_FREE = np.log(0.4 / 0.6)     # ~ -0.405
L_MIN = np.log(0.1192 / 0.8808)   # ~ -2.0
L_MAX = np.log(0.971 / 0.029)     # ~ +3.5

# Subsampling to keep this CPU-only / lightweight (per exposé goal).
SCAN_STRIDE = 2             # process every Nth lidar scan
POINT_STRIDE = 3            # process every Mth point within a scan

# Self-hit exclusion: the LiDAR sees part of the robot's own body on every
# scan (confirmed by sampling ~2000 scans across the whole bag: ~100k close-
# range returns clustered at bearing 40-130 deg, median offset ~1.0m to the
# side of the sensor, same height, at every single scan regardless of where
# the robot is in the room -- physically impossible for real room geometry,
# a signature of a fixed robot-frame reflection). Dropped in the sensor
# frame, before any transform, with a small safety margin around the
# measured cluster (bearing 30-140 deg, range < 1.4m).
SELF_HIT_BEARING_MIN = 30.0   # degrees
SELF_HIT_BEARING_MAX = 140.0  # degrees
SELF_HIT_MAX_RANGE = 1.4      # metres

STATIC_OFFSETS = {
    # from /tf_static, all rotations are identity so this reduces to translation sums
    ("base_footprint", "base_link"): np.array([0.0, 0.0, 0.1305]),
    ("base_link", "rslidar"): np.array([0.065, -0.0125, 0.92875]),
}
BASE_FOOTPRINT_TO_RSLIDAR = (
    STATIC_OFFSETS[("base_footprint", "base_link")]
    + STATIC_OFFSETS[("base_link", "rslidar")]
)


def quat_to_rot(x, y, z, w):
    """Quaternion -> 3x3 rotation matrix."""
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    X, Y, Z = x * s, y * s, z * s
    wX, wY, wZ = w * X, w * Y, w * Z
    xX, xY, xZ = x * X, x * Y, x * Z
    yY, yZ, zZ = y * Y, y * Z, z * Z
    return np.array([
        [1 - (yY + zZ), xY - wZ, xZ + wY],
        [xY + wZ, 1 - (xX + zZ), yZ - wX],
        [xZ - wY, yZ + wX, 1 - (xX + yY)],
    ])


def load_trajectory(reader, tf_conns):
    """Collect odom->base_footprint poses (time, translation, rotation matrix), time-sorted."""
    times, trans, rots = [], [], []
    for conn, ts, raw in reader.messages(connections=tf_conns):
        msg = reader.deserialize(raw, conn.msgtype)
        for tr in msg.transforms:
            if tr.header.frame_id == "odom" and tr.child_frame_id == "base_footprint":
                t = tr.transform.translation
                q = tr.transform.rotation
                times.append(ts)
                trans.append([t.x, t.y, t.z])
                rots.append(quat_to_rot(q.x, q.y, q.z, q.w))
    order = np.argsort(times)
    times = np.array(times)[order]
    trans = np.array(trans)[order]
    rots = np.array(rots)[order]
    return times, trans, rots


def pose_at(times, trans, rots, query_ts):
    """Nearest-neighbour pose lookup by timestamp."""
    idx = np.searchsorted(times, query_ts)
    idx = np.clip(idx, 0, len(times) - 1)
    if idx > 0 and abs(times[idx - 1] - query_ts) < abs(times[idx] - query_ts):
        idx -= 1
    return trans[idx], rots[idx]


def decode_pointcloud(msg):
    """
    PointCloud2 (x,y,z,intensity float32, 16-byte stride) -> Nx3 float array,
    NaNs removed, and robot self-hits removed (see SELF_HIT_* config above).
    Filtering happens here, in the sensor frame, before any transform -- the
    self-hit is a fixed offset from the sensor, so it's only identifiable
    before the points get moved into the world (odom) frame.
    """
    pts = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, 4)
    xyz = pts[:, :3]
    valid = np.isfinite(xyz).all(axis=1)
    xyz = xyz[valid]

    r = np.linalg.norm(xyz, axis=1)
    bearing = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    is_self_hit = (
        (r < SELF_HIT_MAX_RANGE)
        & (bearing > SELF_HIT_BEARING_MIN)
        & (bearing < SELF_HIT_BEARING_MAX)
    )
    return xyz[~is_self_hit]


def raycast_free_voxels_3d(origin_rcz, endpoints_rcz, grid_shape):
    """
    Vectorised 3D ray casting for many rays sharing one origin in a single frame.
    Same idea as a 3D Bresenham/DDA line: for each ray, sample voxels between
    origin and endpoint (excluding the endpoint) and mark them 'free'. All rays
    in the frame are advanced together (vectorised across rays), only the
    per-step loop runs in Python -- this keeps it fast enough for a normal
    laptop CPU with no GPU.
    Returns (row, col, layer) index arrays of free voxels to decrement.
    """
    o_r, o_c, o_z = origin_rcz
    e_r = endpoints_rcz[:, 0].astype(np.float64)
    e_c = endpoints_rcz[:, 1].astype(np.float64)
    e_z = endpoints_rcz[:, 2].astype(np.float64)

    dist_vox = np.sqrt((e_r - o_r) ** 2 + (e_c - o_c) ** 2 + (e_z - o_z) ** 2)
    n_steps = np.maximum(dist_vox.astype(np.int64), 1)
    max_steps = int(n_steps.max()) if len(n_steps) else 0
    if max_steps == 0:
        return (np.array([], dtype=np.int64),) * 3

    free_r, free_c, free_z = [], [], []
    for k in range(max_steps):
        active = k < n_steps
        if not np.any(active):
            continue
        t = k / n_steps[active]
        r = np.round(o_r + t * (e_r[active] - o_r)).astype(np.int64)
        c = np.round(o_c + t * (e_c[active] - o_c)).astype(np.int64)
        z = np.round(o_z + t * (e_z[active] - o_z)).astype(np.int64)
        in_bounds = (
            (r >= 0) & (r < grid_shape[0]) &
            (c >= 0) & (c < grid_shape[1]) &
            (z >= 0) & (z < grid_shape[2])
        )
        free_r.append(r[in_bounds])
        free_c.append(c[in_bounds])
        free_z.append(z[in_bounds])

    if not free_r:
        return (np.array([], dtype=np.int64),) * 3
    return np.concatenate(free_r), np.concatenate(free_c), np.concatenate(free_z)


def write_text_grid(path, state):
    """
    Raw 0/1/2 text grid, one block per Z-layer -- no image/plotting library
    needed to produce or read this file. 0=free, 1=occupied, 2=unknown.
    Layer 0 = bottom of the cut band (closest to the floor).
    """
    n_rows, n_cols, n_layers = state.shape
    with open(path, "w") as f:
        f.write(f"SHAPE {n_rows} {n_cols} {n_layers}\n")
        f.write(f"RESOLUTION_XY {RESOLUTION}\n")
        f.write(f"RESOLUTION_Z {Z_RESOLUTION}\n")
        f.write(f"HEIGHT_BAND {HEIGHT_MIN} {HEIGHT_MAX}\n")
        f.write("VALUES 0=free 1=occupied 2=unknown\n")
        for layer in range(n_layers):
            f.write(f"LAYER {layer}\n")
            for row in state[:, :, layer]:
                f.write("".join(str(v) for v in row))
                f.write("\n")


def main():
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        print("Loading trajectory from /tf ...")
        times, trans, rots = load_trajectory(reader, tf_conns)
        print(f"  {len(times)} odom->base_footprint poses")

        # ---- Pass 1: determine X/Y grid bounds from the robot trajectory + max range.
        # Z bounds are fixed by the height band (HEIGHT_MIN/HEIGHT_MAX), not by the
        # trajectory -- this is the "cut", not a projection.
        pad = MAX_RANGE + 1.0
        x_min, x_max = trans[:, 0].min() - pad, trans[:, 0].max() + pad
        y_min, y_max = trans[:, 1].min() - pad, trans[:, 1].max() + pad
        n_rows = int(np.ceil((y_max - y_min) / RESOLUTION))
        n_cols = int(np.ceil((x_max - x_min) / RESOLUTION))
        n_layers = N_LAYERS
        print(f"Grid: {n_rows} x {n_cols} x {n_layers} voxels "
              f"({(y_max - y_min):.1f}m x {(x_max - x_min):.1f}m x {(HEIGHT_MAX - HEIGHT_MIN):.2f}m), "
              f"resolution={RESOLUTION}m xy / {Z_RESOLUTION}m z")

        log_odds = np.zeros((n_rows, n_cols, n_layers), dtype=np.float32)
        observed = np.zeros((n_rows, n_cols, n_layers), dtype=bool)
        print(f"Grid memory: log_odds={log_odds.nbytes/1e6:.1f}MB, observed={observed.nbytes/1e6:.1f}MB")

        def world_to_voxel(x, y, z):
            col = ((x - x_min) / RESOLUTION).astype(np.int64)
            row = ((y - y_min) / RESOLUTION).astype(np.int64)
            layer = ((z - HEIGHT_MIN) / Z_RESOLUTION).astype(np.int64)
            return row, col, layer

        # ---- Pass 2: process scans (resumable in chunks so a single run stays
        # within a bounded time/memory budget on modest hardware) ----
        ckpt_path = OUT_DIR / "checkpoint.npz"
        start_idx = int(os.environ.get("START_IDX", "0"))
        end_idx_env = os.environ.get("END_IDX")

        # n_total comes straight from the bag's connection metadata (no message
        # bytes read to know the count). Messages are STREAMED one at a time via
        # the reader's generator -- never materialising the whole topic into a
        # Python list (that would pull the whole multi-GB bag into RAM at once).
        n_total = sum(c.msgcount for c in lidar_conns)
        end_idx = int(end_idx_env) if end_idx_env else n_total

        if start_idx > 0 and ckpt_path.exists():
            ckpt = np.load(ckpt_path)
            if (ckpt["n_rows"] == n_rows and ckpt["n_cols"] == n_cols
                    and ckpt["n_layers"] == n_layers):
                log_odds[:] = ckpt["log_odds"]
                observed[:] = ckpt["observed"]
                print(f"Resumed checkpoint at start_idx={start_idx}")
            else:
                print("WARNING: checkpoint grid shape mismatch, starting fresh")

        n_processed = 0

        for i, (conn, ts, raw) in enumerate(reader.messages(connections=lidar_conns)):
            if i < start_idx:
                continue
            if i >= end_idx:
                break
            if (i - start_idx) % SCAN_STRIDE != 0:
                continue
            msg = reader.deserialize(raw, conn.msgtype)

            p_bf, r_bf = pose_at(times, trans, rots, ts)
            origin_odom = p_bf + r_bf @ BASE_FOOTPRINT_TO_RSLIDAR

            pts_rslidar = decode_pointcloud(msg)[::POINT_STRIDE]
            if len(pts_rslidar) == 0:
                n_processed += 1
                continue
            pts_odom = pts_rslidar @ r_bf.T + origin_odom

            # range clip
            rng = np.linalg.norm(pts_odom - origin_odom, axis=1)
            keep = rng < MAX_RANGE
            pts_odom = pts_odom[keep]

            # Z-axis CUT (not a projection): drop points outside the thin
            # height band, everything that remains keeps its real x, y, z.
            keep = (pts_odom[:, 2] > HEIGHT_MIN) & (pts_odom[:, 2] < HEIGHT_MAX)
            pts_odom = pts_odom[keep]
            if len(pts_odom) == 0:
                n_processed += 1
                continue

            o_row, o_col, o_layer = world_to_voxel(
                np.array([origin_odom[0]]), np.array([origin_odom[1]]), np.array([origin_odom[2]])
            )
            o_row, o_col, o_layer = int(o_row[0]), int(o_col[0]), int(np.clip(o_layer[0], 0, n_layers - 1))
            e_rows, e_cols, e_layers = world_to_voxel(pts_odom[:, 0], pts_odom[:, 1], pts_odom[:, 2])
            endpoints_rcz = np.stack([e_rows, e_cols, e_layers], axis=1)

            # free space along each 3D ray
            fr, fc, fz = raycast_free_voxels_3d((o_row, o_col, o_layer), endpoints_rcz, log_odds.shape)
            if len(fr):
                np.add.at(log_odds, (fr, fc, fz), L_FREE)
                observed[fr, fc, fz] = True

            # occupied endpoints
            in_bounds = (
                (e_rows >= 0) & (e_rows < n_rows) &
                (e_cols >= 0) & (e_cols < n_cols) &
                (e_layers >= 0) & (e_layers < n_layers)
            )
            er, ec, ez = e_rows[in_bounds], e_cols[in_bounds], e_layers[in_bounds]
            np.add.at(log_odds, (er, ec, ez), L_OCC)
            observed[er, ec, ez] = True

            # clamp after every scan (matches OctoMap clamping behaviour)
            np.clip(log_odds, L_MIN, L_MAX, out=log_odds)

            n_processed += 1
            if n_processed % 100 == 0:
                print(f"  processed {n_processed}/{(n_total // SCAN_STRIDE) + 1} scans")

        print(f"Done. Processed {n_processed} scans this chunk (raw index {start_idx}..{min(end_idx, n_total)}).")

        # Write atomically (temp file + rename) so a killed/interrupted process
        # never leaves a half-written, corrupt checkpoint behind.
        tmp_path = ckpt_path.with_suffix(".tmp.npz")
        np.savez(tmp_path, log_odds=log_odds, observed=observed,
                 n_rows=n_rows, n_cols=n_cols, n_layers=n_layers,
                 x_min=x_min, y_min=y_min, last_end_idx=min(end_idx, n_total), n_total=n_total)
        os.replace(tmp_path, ckpt_path)
        print(f"Checkpoint saved to {ckpt_path}")

        if min(end_idx, n_total) < n_total:
            print("More scans remain -- run again with a higher START_IDX to continue.")
            return

    # ---- Classify (0=free, 1=occupied, 2=unknown) and write the raw text grid ----
    state = np.full(log_odds.shape, 2, dtype=np.uint8)  # 2 = unknown (never observed)
    state[observed & (log_odds < 0)] = 0                # free
    state[observed & (log_odds > 0)] = 1                # occupied

    n_occ = int((state == 1).sum())
    n_free = int((state == 0).sum())
    n_unk = int((state == 2).sum())
    print(f"Voxel counts -> occupied: {n_occ}, free: {n_free}, unknown: {n_unk}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "occupancy_log_odds.npy", log_odds)

    grid_path = OUT_DIR / "occupancy_grid.txt"
    write_text_grid(grid_path, state)
    print(f"Saved raw text grid: {grid_path}")


if __name__ == "__main__":
    main()
