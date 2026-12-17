"""
Export the V5 Multi-Resolution Hash Grid as OctoMap .bt and .ot files
that the real octovis viewer can open directly.

Two output files:
  v5_map.bt  — binary compressed (smaller, octovis default)
  v5_map.ot  — full tree with log-odds values preserved

How the two V5 tables are exported:
  Fine table  (5cm)  — both occupied AND free entries inserted at 0.05m
                        resolution with their exact log-odds values.
  Coarse table (20cm) — each coarse free voxel is expanded into its
                        4×4×4 = 64 fine child voxels; inserted as free
                        at 0.05m so octovis renders free space correctly.

The resulting .bt is a standard OctoMap file at 0.05m resolution —
identical format to the C++ graph2tree output — so it opens in octovis
exactly the same way.

Usage:
    python src/version5/export_bt.py

Override paths:
    $env:BAG_PATH = "E:\\my_thesis_run"
    $env:OUT_DIR  = "E:\\my_thesis_run\\octomap-project\\outputs"
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path

import numpy as np
import octomap

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR.parent))   # src/

import build_occupancy_grid as bog

from version5.mapper import MultiResMapper
from version5.config import (
    MAX_RANGE, HEIGHT_MIN, HEIGHT_MAX,
    SCAN_STRIDE, POINT_STRIDE,
    BASE_FOOTPRINT_TO_RSLIDAR,
    RESOLUTION_FINE, RESOLUTION_COARSE, Z_RESOLUTION_FINE,
    COARSE_FACTOR,
    L_MIN, L_MAX,
)
from version5.hash_map import EMPTY_KEY

from rosbags.highlevel import AnyReader
from rosbags.typesys   import get_typestore, Stores

BAG_PATH = Path(os.environ.get("BAG_PATH", r"E:\my_thesis_run"))
OUT_DIR  = Path(os.environ.get("OUT_DIR",  str(PROJECT_ROOT / "outputs")))
OUT_BT   = OUT_DIR / "v5_map.bt"
OUT_OT   = OUT_DIR / "v5_map.ot"


# ---------------------------------------------------------------------------
# Step 1 — Run V5 mapper (or load cached coordinates)
# ---------------------------------------------------------------------------

def run_mapper():
    """Run V5 on the full bag, return the mapper + map origin."""
    print("Running V5 mapper on full bag ...")
    t0 = time.perf_counter()

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns    = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        times, trans, rots = bog.load_trajectory(reader, tf_conns)
        pad   = MAX_RANGE + 1.0
        x_min = float(trans[:, 0].min()) - pad
        y_min = float(trans[:, 1].min()) - pad

        mapper = MultiResMapper(x_min, y_min)
        n = 0

        for i, (conn, ts, raw) in enumerate(reader.messages(connections=lidar_conns)):
            if i % SCAN_STRIDE != 0:
                continue
            msg = reader.deserialize(raw, conn.msgtype)
            p_bf, r_bf  = bog.pose_at(times, trans, rots, ts)
            origin_odom = p_bf + r_bf @ BASE_FOOTPRINT_TO_RSLIDAR
            pts = bog.decode_pointcloud(msg)[::POINT_STRIDE]
            if len(pts) == 0:
                n += 1; continue
            pts  = pts @ r_bf.T + origin_odom
            rng  = np.linalg.norm(pts - origin_odom, axis=1)
            pts  = pts[rng < MAX_RANGE]
            keep = (pts[:, 2] > HEIGHT_MIN) & (pts[:, 2] < HEIGHT_MAX)
            pts  = pts[keep]
            if len(pts) == 0:
                n += 1; continue
            mapper.insert_scan(origin_odom, pts)
            n += 1
            if n % 200 == 0:
                print(f"  {n} scans ...")

    print(f"  Done — {n} scans in {time.perf_counter()-t0:.1f}s")
    return mapper, x_min, y_min


# ---------------------------------------------------------------------------
# Step 2 — Build OcTree from both hash tables
# ---------------------------------------------------------------------------

def build_octree(mapper, x_min: float, y_min: float) -> octomap.OcTree:
    """
    Insert all V5 voxels into an OctoMap OcTree at 0.05m resolution.

    Fine table  → insert each entry directly (occupied or free).
    Coarse table → expand each 20cm coarse voxel into 64 fine 5cm child
                   voxels; insert all as free so octovis shows free space.
    """
    print("\nBuilding OcTree ...")
    tree = octomap.OcTree(RESOLUTION_FINE)
    tree.setProbHit(0.7)
    tree.setProbMiss(0.4)
    tree.setClampingThresMin(0.1192)
    tree.setClampingThresMax(0.971)

    # ---- Fine table: insert occupied + near-surface free -------------------
    fk = mapper._fine_keys
    fv = mapper._fine_vals
    active = fk != EMPTY_KEY
    pk  = fk[active]
    pv  = fv[active]

    vys = (pk >> np.int64(32)).astype(np.int64)
    vxs = ((pk >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.int64)
    vzs = (pk & np.int64(0xFF)).astype(np.int64)

    xs = x_min  + (vxs + 0.5) * RESOLUTION_FINE
    ys = y_min  + (vys + 0.5) * RESOLUTION_FINE
    zs = HEIGHT_MIN + (vzs + 0.5) * Z_RESOLUTION_FINE

    pts = np.column_stack([xs, ys, zs]).astype(np.float64)

    print(f"  Inserting {len(pts):,} fine voxels (occupied + near-surface free) ...")
    n_occ  = int((pv > 0).sum())
    n_free = int((pv < 0).sum())

    for i in range(len(pts)):
        is_occ = bool(pv[i] > 0)
        node   = tree.updateNode(pts[i], is_occ)
        node.setValue(float(np.clip(pv[i], float(L_MIN), float(L_MAX))))

    print(f"    occupied: {n_occ:,}   free: {n_free:,}")

    # ---- Coarse table: expand each coarse voxel into 64 fine children ------
    ck = mapper._coarse_keys
    cv = mapper._coarse_vals
    c_active = ck != EMPTY_KEY
    cpk = ck[c_active]
    cpv = cv[c_active]

    c_vys = (cpk >> np.int64(32)).astype(np.int64)
    c_vxs = ((cpk >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.int64)
    c_vzs = (cpk & np.int64(0xFF)).astype(np.int64)

    # Child offsets within a coarse voxel (0,1,2,3 in each axis)
    off = np.arange(COARSE_FACTOR)
    ox, oy_off, oz = np.meshgrid(off, off, off)   # 4×4×4 = 64 children
    ox     = ox.ravel().astype(np.int64)
    oy_off = oy_off.ravel().astype(np.int64)
    oz     = oz.ravel().astype(np.int64)

    print(f"  Expanding {c_active.sum():,} coarse free voxels "
          f"→ {c_active.sum() * 64:,} fine children ...")

    for i in range(len(c_vys)):
        # Fine voxel indices for all 64 children of this coarse voxel
        fine_vy = c_vys[i] * COARSE_FACTOR + oy_off
        fine_vx = c_vxs[i] * COARSE_FACTOR + ox
        fine_vz = c_vzs[i] * COARSE_FACTOR + oz

        cx = x_min  + (fine_vx + 0.5) * RESOLUTION_FINE
        cy = y_min  + (fine_vy + 0.5) * RESOLUTION_FINE
        cz = HEIGHT_MIN + (fine_vz + 0.5) * Z_RESOLUTION_FINE

        child_pts = np.column_stack([cx, cy, cz]).astype(np.float64)
        log_val   = float(np.clip(cpv[i], float(L_MIN), float(L_MAX)))

        for j in range(len(child_pts)):
            node = tree.updateNode(child_pts[j], False)   # free
            node.setValue(log_val)

        if i > 0 and i % 5000 == 0:
            print(f"    {i:,}/{c_active.sum():,} coarse voxels expanded ...")

    print("  Updating inner occupancy ...")
    tree.updateInnerOccupancy()

    n_leaves = sum(1 for _ in tree.begin_leafs())
    print(f"  OcTree: {n_leaves:,} leaf nodes")
    return tree


# ---------------------------------------------------------------------------
# Step 3 — Write .bt and .ot files
# ---------------------------------------------------------------------------

def write_outputs(tree: octomap.OcTree):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Binary compressed (.bt) — what octovis opens by default
    tree.writeBinary(str(OUT_BT).encode())
    bt_mb = OUT_BT.stat().st_size / 1e6
    print(f"\n  Saved .bt  : {OUT_BT}")
    print(f"             : {bt_mb:.2f} MB")

    # Full tree with log-odds (.ot) — preserves exact probability values
    tree.write(str(OUT_OT).encode())
    ot_mb = OUT_OT.stat().st_size / 1e6
    print(f"  Saved .ot  : {OUT_OT}")
    print(f"             : {ot_mb:.2f} MB")

    print(f"\nOpen in octovis:")
    print(f"  octovis \"{OUT_BT}\"")
    print(f"\nOr drag-and-drop the .bt file onto the octovis window.")
    print(f"\nFor comparison, the C++ OctoMap baseline is:")
    print(f"  octovis \"{OUT_DIR / 'thesis_tree.bt'}\"")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("V5 → OctoMap .bt export")
    print("  Fine 5cm + Coarse 20cm → single 0.05m OcTree")
    print("=" * 60)

    mapper, x_min, y_min = run_mapper()
    tree = build_octree(mapper, x_min, y_min)
    write_outputs(tree)


if __name__ == "__main__":
    main()
