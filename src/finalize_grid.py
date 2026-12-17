"""Finalize a completed checkpoint into occupancy_log_odds.npy + occupancy_grid.txt
without re-processing the bag (use when the main run's processing finished but
the write step got interrupted)."""
import os
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path(os.environ.get("OUT_DIR", str(Path(__file__).resolve().parent.parent / "outputs")))
ckpt_path = OUT_DIR / "checkpoint.npz"

t0 = time.time()
ckpt = np.load(ckpt_path)
log_odds = ckpt["log_odds"]
observed = ckpt["observed"]
n_rows, n_cols, n_layers = int(ckpt["n_rows"]), int(ckpt["n_cols"]), int(ckpt["n_layers"])
print(f"Loaded checkpoint: shape={log_odds.shape}, last_end_idx={int(ckpt['last_end_idx'])}/{int(ckpt['n_total'])} ({time.time()-t0:.1f}s)")

state = np.full(log_odds.shape, 2, dtype=np.uint8)
state[observed & (log_odds < 0)] = 0
state[observed & (log_odds > 0)] = 1
n_occ, n_free, n_unk = int((state == 1).sum()), int((state == 0).sum()), int((state == 2).sum())
print(f"Voxel counts -> occupied: {n_occ}, free: {n_free}, unknown: {n_unk} ({time.time()-t0:.1f}s)")

npy_path = OUT_DIR / "occupancy_log_odds.npy"
tmp_npy = OUT_DIR / "occupancy_log_odds.tmp.npy"
np.save(tmp_npy, log_odds)
os.replace(tmp_npy, npy_path)
print(f"Saved {npy_path} ({time.time()-t0:.1f}s)")

grid_path = OUT_DIR / "occupancy_grid.txt"
tmp_grid = OUT_DIR / "occupancy_grid.tmp.txt"
with open(tmp_grid, "w") as f:
    f.write(f"SHAPE {n_rows} {n_cols} {n_layers}\n")
    f.write("VALUES 0=free 1=occupied 2=unknown\n")
    for layer in range(n_layers):
        f.write(f"LAYER {layer}\n")
        for row in state[:, :, layer]:
            f.write("".join(str(v) for v in row))
            f.write("\n")
os.replace(tmp_grid, grid_path)
print(f"Saved {grid_path} ({time.time()-t0:.1f}s)")
