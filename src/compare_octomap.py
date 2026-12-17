"""
Parallel run: feed the SAME filtered LiDAR data (same self-hit filter, same
height-band cut, same scan/point subsampling, same resolution, same log-odds
parameters -- OctoMap's own defaults, which is what our script already
matches) into the REAL OctoMap C++ library (via its Python bindings), so it
can be compared directly against our own dense-grid implementation.

Everything upstream of "hand points to the mapper" (bag reading, trajectory,
point decoding, self-hit filter, height-band cut) is imported from
build_occupancy_grid.py so both runs see byte-for-byte the same input scans --
the only thing that differs is what OWNS the occupancy update: our manual
NumPy log-odds/ray-cast code vs octomap.OcTree.insertPointCloud (the actual
paper's reference implementation).

Resumable in chunks the same way as build_occupancy_grid.py (uses OctoMap's
own binary tree format, .bt, as the checkpoint).
"""
import os
import time
from pathlib import Path
import numpy as np
import octomap
from rosbags.highlevel import AnyReader
from rosbags.typesys import get_typestore, Stores

import build_occupancy_grid as bog

BAG_PATH = bog.BAG_PATH
OUT_DIR = bog.OUT_DIR
RESOLUTION = bog.RESOLUTION
MAX_RANGE = bog.MAX_RANGE
HEIGHT_MIN = bog.HEIGHT_MIN
HEIGHT_MAX = bog.HEIGHT_MAX
SCAN_STRIDE = bog.SCAN_STRIDE
POINT_STRIDE = bog.POINT_STRIDE
BASE_FOOTPRINT_TO_RSLIDAR = bog.BASE_FOOTPRINT_TO_RSLIDAR

ckpt_bt = OUT_DIR / "octomap_checkpoint.bt"
start_idx = int(os.environ.get("START_IDX", "0"))
end_idx_env = os.environ.get("END_IDX")


def main():
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
        tf_conns = [c for c in reader.connections if c.topic == "/tf"]
        lidar_conns = [c for c in reader.connections if c.topic == "/rslidar_points"]

        print("Loading trajectory from /tf ...")
        times, trans, rots = bog.load_trajectory(reader, tf_conns)
        print(f"  {len(times)} odom->base_footprint poses")

        tree = octomap.OcTree(RESOLUTION)
        # Confirm we're using OctoMap's own defaults (which is what our script
        # was matched to): probHit=0.7, probMiss=0.4, clamping 0.1192/0.971.
        print(f"OcTree defaults -> probHit={tree.getProbHit():.3f} probMiss={tree.getProbMiss():.3f} "
              f"clampMin={tree.getClampingThresMin():.4f} clampMax={tree.getClampingThresMax():.4f} "
              f"resolution={tree.getResolution()}")

        if start_idx > 0 and ckpt_bt.exists():
            tree.readBinary(str(ckpt_bt).encode())
            print(f"Resumed OctoMap checkpoint at start_idx={start_idx}, leaves so far={tree.getNumLeafNodes()}")

        n_total = sum(c.msgcount for c in lidar_conns)
        end_idx = int(end_idx_env) if end_idx_env else n_total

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

            pts_rslidar = bog.decode_pointcloud(msg)[::POINT_STRIDE]  # self-hit filter already applied inside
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

            # This one call replaces our entire raycast_free_voxels_3d() +
            # np.add.at() + np.clip() block -- OctoMap does the ray casting,
            # log-odds update, and clamping internally in C++.
            tree.insertPointCloud(pts_odom.astype(np.float64), origin_odom.astype(np.float64),
                                   maxrange=MAX_RANGE, lazy_eval=True)

            n_processed += 1
            if n_processed % 100 == 0:
                print(f"  processed {n_processed} scans this chunk ({time.time()-t0:.1f}s)")

        tree.updateInnerOccupancy()  # required after lazy_eval inserts
        tmp_bt = ckpt_bt.with_suffix(".tmp.bt")
        tree.writeBinary(str(tmp_bt).encode())
        os.replace(tmp_bt, ckpt_bt)
        print(f"Done. Processed {n_processed} scans this chunk (raw index {start_idx}..{min(end_idx, n_total)}) "
              f"in {time.time()-t0:.1f}s. Checkpoint saved to {ckpt_bt}")

        if min(end_idx, n_total) < n_total:
            print("More scans remain -- run again with a higher START_IDX to continue.")
            return

    # ---- Final report ----
    print("\n=== Real OctoMap final stats ===")
    print(f"leaf nodes:         {tree.getNumLeafNodes()}")
    print(f"total nodes:        {tree.calcNumNodes()}")
    print(f"tree depth:         {tree.getTreeDepth()}")
    print(f"memoryUsage():      {tree.memoryUsage()/1e6:.2f} MB  (actual sparse octree)")
    print(f"memoryFullGrid():   {tree.memoryFullGrid()/1e6:.2f} MB  (what a dense grid at this resolution/extent would cost)")

    n_occ = n_free = 0
    for leaf in tree.begin_leafs():
        if tree.isNodeOccupied(leaf):
            n_occ += 1
        else:
            n_free += 1
    print(f"occupied leaves:    {n_occ}")
    print(f"free leaves:        {n_free}")

    report_path = OUT_DIR / "octomap_comparison_report.txt"
    with open(report_path, "w") as f:
        f.write("Real OctoMap (C++ core, octomap-python bindings) vs. our dense-grid script\n")
        f.write("Same input: same bag, same self-hit filter, same height-band cut (0.05-1.40m),\n")
        f.write(f"same resolution ({RESOLUTION}m), same scan/point subsampling, same log-odds defaults.\n\n")
        f.write(f"leaf nodes:       {tree.getNumLeafNodes()}\n")
        f.write(f"total nodes:      {tree.calcNumNodes()}\n")
        f.write(f"tree depth:       {tree.getTreeDepth()}\n")
        f.write(f"memoryUsage:      {tree.memoryUsage()/1e6:.2f} MB (actual sparse octree)\n")
        f.write(f"memoryFullGrid:   {tree.memoryFullGrid()/1e6:.2f} MB (dense-grid equivalent, for comparison)\n")
        f.write(f"occupied leaves:  {n_occ}\n")
        f.write(f"free leaves:      {n_free}\n")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
