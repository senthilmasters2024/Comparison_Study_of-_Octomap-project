# bag_to_octomap_graph.py
# Converts a ROS2 bag (.db3) with /rslidar_points + /tf into an octomap
# BINARY .graph file that graph2tree.exe can read via readBinary().
#
# Binary format reverse-engineered from ScanGraph.cpp / Vector3.cpp / Quaternion.cpp:
#   ScanGraph:  uint32 n_nodes | [nodes...] | uint32 n_edges | [edges...]
#   ScanNode:   Pointcloud | Pose6D | uint32 id
#   Pointcloud: uint32 n_pts | [Vector3 * n_pts]
#   Vector3:    int32=3 | double x | double y | double z          (28 bytes)
#   Pose6D:     Vector3(translation) | Quaternion(rotation)
#   Quaternion: int32=4 | double u(w) | double x | double y | double z  (36 bytes)
#
# Usage (PowerShell):
#   $env:BAG_PATH = "E:\my_thesis_run"
#   python src/bag_to_octomap_graph.py

import os
import struct
import math
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_typestore, Stores

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
BAG_PATH     = Path(os.environ.get("BAG_PATH", str(PROJECT_ROOT / "data")))
OUT_DIR      = Path(os.environ.get("OUT_DIR",  str(PROJECT_ROOT / "outputs")))
OUT_GRAPH    = OUT_DIR / "thesis_scan.graph"

# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
SCAN_STRIDE  = 2    # use every Nth lidar scan
POINT_STRIDE = 3    # use every Mth point per scan
MAX_RANGE    = 12.0

# Self-hit exclusion (robot body reflections in sensor frame)
SELF_HIT_BEARING_MIN = 30.0
SELF_HIT_BEARING_MAX = 140.0
SELF_HIT_MAX_RANGE   = 1.4

# Static TF: base_footprint -> base_link -> rslidar (pure translations, no rotation)
BF_TO_RSLIDAR = np.array([0.065, -0.0125, 0.1305 + 0.92875])

# ---------------------------------------------------------------------------
# Binary encoding helpers (little-endian, matching MSVC on Windows)
# ---------------------------------------------------------------------------

def encode_vector3(x, y, z):
    return struct.pack('<i', 3) + struct.pack('<3d', float(x), float(y), float(z))


def encode_quaternion(w, x, y, z):
    # octomap order: u(w) first, then x y z
    return struct.pack('<i', 4) + struct.pack('<4d', float(w), float(x), float(y), float(z))


def encode_pose6d(tx, ty, tz, qw, qx, qy, qz):
    return encode_vector3(tx, ty, tz) + encode_quaternion(qw, qx, qy, qz)


def encode_pointcloud(pts):
    # pts: Nx3 numpy array (float32 or float64)
    n = len(pts)
    buf = struct.pack('<I', n)
    for p in pts:
        buf += encode_vector3(p[0], p[1], p[2])
    return buf


def encode_scan_node(pts, tx, ty, tz, qw, qx, qy, qz, node_id):
    return (encode_pointcloud(pts)
            + encode_pose6d(tx, ty, tz, qw, qx, qy, qz)
            + struct.pack('<I', node_id))


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def quat_to_rot(x, y, z, w):
    n = x*x + y*y + z*z + w*w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    X, Y, Z = x*s, y*s, z*s
    wX, wY, wZ = w*X, w*Y, w*Z
    xX, xY, xZ = x*X, x*Y, x*Z
    yY, yZ, zZ = y*Y, y*Z, z*Z
    return np.array([
        [1-(yY+zZ), xY-wZ,   xZ+wY ],
        [xY+wZ,   1-(xX+zZ), yZ-wX ],
        [xZ-wY,   yZ+wX,   1-(xX+yY)],
    ])


def rot_to_quat(R):
    trace = R[0,0] + R[1,1] + R[2,2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2,1] - R[1,2]) * s
        y = (R[0,2] - R[2,0]) * s
        z = (R[1,0] - R[0,1]) * s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2.0 * math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
        w = (R[2,1] - R[1,2]) / s
        x = 0.25 * s
        y = (R[0,1] + R[1,0]) / s
        z = (R[0,2] + R[2,0]) / s
    elif R[1,1] > R[2,2]:
        s = 2.0 * math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
        w = (R[0,2] - R[2,0]) / s
        x = (R[0,1] + R[1,0]) / s
        y = 0.25 * s
        z = (R[1,2] + R[2,1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
        w = (R[1,0] - R[0,1]) / s
        x = (R[0,2] + R[2,0]) / s
        y = (R[1,2] + R[2,1]) / s
        z = 0.25 * s
    return w, x, y, z


# ---------------------------------------------------------------------------
# TF and point cloud helpers
# ---------------------------------------------------------------------------

def load_trajectory(reader, tf_conns):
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
    return (np.array(times)[order],
            np.array(trans)[order],
            np.array(rots)[order])


def pose_at(times, trans, rots, query_ts):
    idx = int(np.searchsorted(times, query_ts))
    idx = max(0, min(idx, len(times) - 1))
    if idx > 0 and abs(times[idx-1] - query_ts) < abs(times[idx] - query_ts):
        idx -= 1
    return trans[idx], rots[idx]


def sensor_pose_in_odom(bf_trans, bf_rot):
    rslidar_trans = bf_trans + bf_rot @ BF_TO_RSLIDAR
    return rslidar_trans, bf_rot   # rotation same (static tf has identity rotation)


def decode_pointcloud(msg):
    pts  = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, 4)
    xyz  = pts[:, :3].copy()
    mask = np.isfinite(xyz).all(axis=1)
    xyz  = xyz[mask]
    r       = np.linalg.norm(xyz, axis=1)
    bearing = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    drop = (
        ((r < SELF_HIT_MAX_RANGE) & (bearing > SELF_HIT_BEARING_MIN) & (bearing < SELF_HIT_BEARING_MAX))
        | (r > MAX_RANGE)
        | (r < 0.1)
    )
    return xyz[~drop]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Bag:    {BAG_PATH}")
    print(f"Output: {OUT_GRAPH}\n")

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns = [c for c in reader.connections if c.topic in ("/tf", "/tf_static")]
        pc_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        print("Loading TF trajectory...")
        tf_times, tf_trans, tf_rots = load_trajectory(reader, tf_conns)
        print(f"  {len(tf_times)} poses\n")

        node_bufs   = []
        scan_count  = 0

        print("Processing lidar scans...")
        for conn, ts, raw in reader.messages(connections=pc_conns):
            scan_count += 1
            if scan_count % SCAN_STRIDE != 0:
                continue

            msg = reader.deserialize(raw, conn.msgtype)
            pts = decode_pointcloud(msg)
            if len(pts) < 10:
                continue

            pts = pts[::POINT_STRIDE]

            bf_t, bf_r           = pose_at(tf_times, tf_trans, tf_rots, ts)
            sensor_t, sensor_r   = sensor_pose_in_odom(bf_t, bf_r)
            qw, qx, qy, qz       = rot_to_quat(sensor_r)

            node_id = len(node_bufs)
            node_bufs.append(encode_scan_node(
                pts,
                sensor_t[0], sensor_t[1], sensor_t[2],
                qw, qx, qy, qz,
                node_id
            ))

            if len(node_bufs) % 100 == 0:
                print(f"  {len(node_bufs)} scans encoded ({scan_count}/2077)...")

    n_nodes = len(node_bufs)
    print(f"\n{n_nodes} scans ready. Writing binary graph...")

    with open(OUT_GRAPH, 'wb') as f:
        f.write(struct.pack('<I', n_nodes))
        for buf in node_bufs:
            f.write(buf)
        f.write(struct.pack('<I', 0))   # 0 edges

    size_mb = OUT_GRAPH.stat().st_size / (1024*1024)
    print(f"Written: {OUT_GRAPH} ({size_mb:.1f} MB)")
    print(f"\nRun graph2tree:")
    print(f'  cd octomap-cpp\\build\\octomap\\Release')
    print(f'  .\\graph2tree.exe -i "..\\..\\..\\..\\..\\outputs\\thesis_scan.graph" -o thesis_tree.bt -res 0.1')


if __name__ == "__main__":
    main()
