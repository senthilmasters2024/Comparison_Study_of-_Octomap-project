"""
Convert Python occupancy-grid checkpoints to OctoMap .bt/.ot files
that octovis can open directly.

Writes four files to outputs/:
  python_dense_grid.bt    -- dense grid as binary occupancy tree
  python_dense_grid.ot    -- dense grid with log-odds probabilities
  python_sparse_grid.bt   -- sparse grid as binary occupancy tree
  python_sparse_grid.ot   -- sparse grid with log-odds probabilities

Open in octovis (compare all three implementations):
  octovis outputs/python_dense_grid.bt
  octovis outputs/python_sparse_grid.bt
  octovis outputs/thesis_tree.bt          <- C++ OctoMap reference

Usage:
    python src/export_python_to_bt.py
"""
from __future__ import annotations
import os
import time
from pathlib import Path

import numpy as np
import octomap

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_DIR      = Path(os.environ.get("OUT_DIR", str(PROJECT_ROOT / "outputs")))

# Must match build_occupancy_grid.py / sparse_occupancy_grid.py
RESOLUTION   = 0.05
Z_RESOLUTION = 0.05
HEIGHT_MIN   = 0.05

# Bit-packing constants from sparse_occupancy_grid.py
ROW_SHIFT = 32
COL_SHIFT = 8


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_tree() -> octomap.OcTree:
    tree = octomap.OcTree(RESOLUTION)
    tree.setProbHit(0.7)
    tree.setProbMiss(0.4)
    tree.setClampingThresMin(0.1192)
    tree.setClampingThresMax(0.971)
    return tree


def _insert_and_write(tree, occ_pts, occ_vals, free_pts, free_vals,
                      out_bt: Path, out_ot: Path, t0: float):
    print(f"  Setting {len(occ_pts):,} occupied nodes ...")
    t1 = time.time()
    for i, pt in enumerate(occ_pts):
        node = tree.updateNode(pt, True)
        node.setValue(float(occ_vals[i]))
        if (i + 1) % 25000 == 0:
            print(f"    {i+1:,} / {len(occ_pts):,}  ({time.time()-t1:.1f}s)")

    print(f"  Setting {len(free_pts):,} free nodes ...")
    t2 = time.time()
    for i, pt in enumerate(free_pts):
        node = tree.updateNode(pt, False)
        node.setValue(float(free_vals[i]))
        if (i + 1) % 100000 == 0:
            print(f"    {i+1:,} / {len(free_pts):,}  ({time.time()-t2:.1f}s)")

    tree.updateInnerOccupancy()

    n_occ = n_free = 0
    for leaf in tree.begin_leafs():
        if tree.isNodeOccupied(leaf):
            n_occ += 1
        else:
            n_free += 1

    print(f"  Leaf nodes: {tree.getNumLeafNodes():,}  "
          f"(occupied={n_occ:,}  free={n_free:,})  "
          f"RAM={tree.memoryUsage()/1e6:.2f} MB  "
          f"({time.time()-t0:.1f}s)")

    tree.writeBinary(str(out_bt).encode())
    print(f"  Wrote {out_bt.name}  ({out_bt.stat().st_size/1e6:.2f} MB)")

    tree.write(str(out_ot).encode())
    print(f"  Wrote {out_ot.name}  ({out_ot.stat().st_size/1e6:.2f} MB)")


def _to_world(rows, cols, layers, x_min, y_min):
    x = x_min      + (cols   + 0.5) * RESOLUTION
    y = y_min      + (rows   + 0.5) * RESOLUTION
    z = HEIGHT_MIN + (layers + 0.5) * Z_RESOLUTION
    return np.column_stack([x, y, z]).astype(np.float64)


# ---------------------------------------------------------------------------
# Dense grid export
# ---------------------------------------------------------------------------

def export_dense():
    ckpt_path = OUT_DIR / "checkpoint.npz"
    if not ckpt_path.exists():
        print(f"  SKIP: {ckpt_path.name} not found.")
        return

    print(f"\n{'='*60}")
    print(f"DENSE GRID  →  python_dense_grid.bt / .ot")
    print(f"{'='*60}")
    t0 = time.time()

    ckpt     = np.load(ckpt_path)
    log_odds = ckpt["log_odds"]
    observed = ckpt["observed"]
    x_min    = float(ckpt["x_min"])
    y_min    = float(ckpt["y_min"])
    print(f"  Grid shape : {log_odds.shape[0]} x {log_odds.shape[1]} x {log_odds.shape[2]}")

    occ_r,  occ_c,  occ_l  = np.where(observed & (log_odds > 0))
    free_r, free_c, free_l = np.where(observed & (log_odds < 0))
    print(f"  Occupied   : {len(occ_r):,}    Free: {len(free_r):,}")

    occ_pts  = _to_world(occ_r,  occ_c,  occ_l,  x_min, y_min)
    free_pts = _to_world(free_r, free_c, free_l, x_min, y_min)
    occ_vals  = log_odds[occ_r,  occ_c,  occ_l ].astype(np.float64)
    free_vals = log_odds[free_r, free_c, free_l].astype(np.float64)

    tree = _make_tree()
    _insert_and_write(
        tree, occ_pts, occ_vals, free_pts, free_vals,
        OUT_DIR / "python_dense_grid.bt",
        OUT_DIR / "python_dense_grid.ot",
        t0,
    )


# ---------------------------------------------------------------------------
# Sparse grid export
# ---------------------------------------------------------------------------

def export_sparse():
    ckpt_path = OUT_DIR / "sparse_checkpoint.npz"
    if not ckpt_path.exists():
        print(f"  SKIP: {ckpt_path.name} not found.")
        return

    print(f"\n{'='*60}")
    print(f"SPARSE GRID  →  python_sparse_grid.bt / .ot")
    print(f"{'='*60}")
    t0 = time.time()

    ckpt        = np.load(ckpt_path)
    sparse_keys = ckpt["keys"]   # packed int64
    sparse_vals = ckpt["vals"]   # float32 log-odds
    x_min       = float(ckpt["x_min"])
    y_min       = float(ckpt["y_min"])
    print(f"  Sparse entries : {len(sparse_keys):,}")

    # Unpack bit-packed keys → (row, col, layer)
    rows   = (sparse_keys >> ROW_SHIFT).astype(np.int64)
    cols   = ((sparse_keys >> COL_SHIFT) & 0xFFFFFF).astype(np.int64)
    layers = (sparse_keys & 0xFF).astype(np.int64)

    occ_mask  = sparse_vals > 0
    free_mask = sparse_vals < 0
    print(f"  Occupied   : {occ_mask.sum():,}    Free: {free_mask.sum():,}")

    occ_pts  = _to_world(rows[occ_mask],  cols[occ_mask],  layers[occ_mask],  x_min, y_min)
    free_pts = _to_world(rows[free_mask], cols[free_mask], layers[free_mask], x_min, y_min)
    occ_vals  = sparse_vals[occ_mask ].astype(np.float64)
    free_vals = sparse_vals[free_mask].astype(np.float64)

    tree = _make_tree()
    _insert_and_write(
        tree, occ_pts, occ_vals, free_pts, free_vals,
        OUT_DIR / "python_sparse_grid.bt",
        OUT_DIR / "python_sparse_grid.ot",
        t0,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    export_dense()
    export_sparse()

    print(f"\n{'='*60}")
    print("All done. Open in octovis to compare:")
    print(f"  outputs\\python_dense_grid.bt   (Python dense,  0.05 m)")
    print(f"  outputs\\python_sparse_grid.bt  (Python sparse, 0.05 m)")
    print(f"  outputs\\thesis_tree.bt         (C++ OctoMap,   0.10 m)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
