"""
Map Accuracy Evaluation — All Python implementations vs C++ OctoMap ground truth
=================================================================================

TWO comparison options are run back-to-back:

  Option A — Same-resolution (0.05 m)
    Ground truth : outputs/octomap_checkpoint.bt  (OctoMap Python bindings,
                   compare_octomap.py, 0.05 m, same input as Python versions)
    Python grids : compared directly at 0.05 m — NO downsampling.
    Why          : Truly apples-to-apples; both maps built from same bag at
                   the same resolution with identical log-odds parameters.
    Prerequisite : run compare_octomap.py first to produce octomap_checkpoint.bt.

  Option B — Standard-resolution (0.1 m)
    Ground truth : outputs/thesis_tree_readable.pcd  (C++ OctoMap graph2tree.exe,
                   0.1 m, the tool's default / robotics convention)
    Python grids : downsampled 0.05 m → 0.1 m (2×2 max-pool) before comparison.
    Why          : 0.1 m is the OctoMap canonical resolution (Hornung et al. 2013)
                   and the standard for indoor robot navigation.

Implementations evaluated (from saved output files):
  V1 Dense  — outputs/checkpoint.npz
  V1 Sparse — outputs/sparse_checkpoint.npz
  V3        — outputs/v3_map.npy
  V5        — outputs/v5_occupied.npz

V2 is excluded: only one partial tile (tile_8_4.npz) was persisted by the
sliding-window manager; the full map state was not saved to disk.

Metrics (occupied-cell classification against ground truth):
  Precision — of Python occupied cells, what fraction GT confirms
  Recall    — of GT occupied cells, what fraction Python detects
  F1        — harmonic mean of precision and recall
  Jaccard   — intersection over union  (TP / (TP + FP + FN))

Outputs:
  reports/accuracy_report.txt          — combined Option A + B metrics table
  outputs/accuracy_comparison_A.png    — bar chart Option A (0.05 m)
  outputs/accuracy_comparison_B.png    — bar chart Option B (0.1 m)
  outputs/accuracy_overlay_A.png       — TP/FP/FN overlay maps Option A
  outputs/accuracy_overlay_B.png       — TP/FP/FN overlay maps Option B
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_DIR      = PROJECT_ROOT / "outputs"
REPORTS_DIR  = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

GT_RES_B = 0.1    # Option B: OctoMap C++ graph2tree default resolution
PY_RES   = 0.05   # all Python implementations

OCCUPIED = 1

# V3 does not persist x_min/y_min in its timing JSON.
# All implementations derive it identically from the same bag:
#   x_min = trans[:,0].min() - (MAX_RANGE + 1.0)
# This matches V1 Dense checkpoint.npz values exactly.
V3_X_MIN = -13.0
V3_Y_MIN = -22.9816487468958


# ---------------------------------------------------------------------------
# Ground truth loaders
# ---------------------------------------------------------------------------

def load_octomap_pcd_gt(pcd_path: Path) -> tuple[np.ndarray, float, float, float]:
    """
    Read ASCII PCD of occupied voxels (Option B ground truth).
    Returns (2D top-down grid, x_min, y_min, resolution).
    """
    pts: list[list[float]] = []
    reading = False
    with open(pcd_path) as f:
        for line in f:
            stripped = line.strip()
            if stripped == "DATA ascii":
                reading = True
                continue
            if reading:
                vals = stripped.split()
                if len(vals) == 3:
                    pts.append([float(v) for v in vals])

    if not pts:
        raise ValueError(f"No points found in {pcd_path}")

    arr = np.array(pts)
    x, y = arr[:, 0], arr[:, 1]
    x_min, y_min = float(x.min()), float(y.min())
    res = GT_RES_B

    cols = np.round((x - x_min) / res).astype(int)
    rows = np.round((y - y_min) / res).astype(int)
    grid = np.zeros((int(rows.max()) + 1, int(cols.max()) + 1), dtype=np.uint8)
    grid[rows, cols] = OCCUPIED
    return grid, x_min, y_min, res


def load_octomap_bt_gt(bt_path: Path) -> tuple[np.ndarray, float, float, float]:
    """
    Read a .bt binary OctoMap file and extract occupied voxels as a 2D
    top-down grid (Option A ground truth).
    Returns (grid, x_min, y_min, resolution).
    Requires the 'octomap' Python bindings (pip install octomap-python).
    """
    try:
        import octomap
    except ImportError:
        raise ImportError(
            "octomap Python bindings not found. "
            "Install with: pip install octomap-python"
        )

    tree = octomap.OcTree(1.0)        # resolution is overridden on load
    tree.readBinary(str(bt_path).encode())
    res = float(tree.getResolution())

    xs, ys = [], []
    for leaf in tree.begin_leafs():
        if tree.isNodeOccupied(leaf):
            coord = leaf.getCoordinate()
            xs.append(coord[0])
            ys.append(coord[1])

    if not xs:
        raise ValueError(f"No occupied leaves found in {bt_path}")

    xs = np.array(xs, dtype=np.float64)
    ys = np.array(ys, dtype=np.float64)
    x_min, y_min = float(xs.min()), float(ys.min())

    cols = np.round((xs - x_min) / res).astype(int)
    rows = np.round((ys - y_min) / res).astype(int)
    grid = np.zeros((int(rows.max()) + 1, int(cols.max()) + 1), dtype=np.uint8)
    grid[rows, cols] = OCCUPIED
    return grid, x_min, y_min, res


# ---------------------------------------------------------------------------
# Per-implementation 2D top-down loaders (all at PY_RES = 0.05 m)
# ---------------------------------------------------------------------------

def v1_dense_topdown(ckpt_path: Path) -> tuple[np.ndarray, float, float]:
    ck       = np.load(ckpt_path)
    log_odds = ck["log_odds"]   # (ny, nx, nz)
    observed = ck["observed"]   # bool  (ny, nx, nz)
    occ_2d   = (observed & (log_odds > 0)).any(axis=2).astype(np.uint8)
    return occ_2d, float(ck["x_min"]), float(ck["y_min"])


def v1_sparse_topdown(sparse_path: Path, dense_path: Path) -> tuple[np.ndarray, float, float]:
    """Reconstruct sparse keys/vals into a dense 2D grid."""
    s = np.load(sparse_path)
    d = np.load(dense_path)
    n_rows   = int(d["n_rows"])
    n_cols   = int(d["n_cols"])
    n_layers = int(d["n_layers"])

    keys = s["keys"]
    vals = s["vals"]
    ROW_SHIFT, COL_SHIFT = 32, 8
    rows   = (keys >> ROW_SHIFT).astype(np.int64)
    cols   = ((keys >> COL_SHIFT) & np.int64(0xFFFFFF)).astype(np.int64)
    layers = (keys & np.int64(0xFF)).astype(np.int64)

    valid  = ((rows >= 0) & (rows < n_rows) &
              (cols >= 0) & (cols < n_cols) &
              (layers >= 0) & (layers < n_layers))
    rows, cols, vals = rows[valid], cols[valid], vals[valid]

    occ_3d = np.zeros((n_rows, n_cols, n_layers), dtype=np.uint8)
    occ_mask = vals > 0
    occ_3d[rows[occ_mask], cols[occ_mask], layers[occ_mask]] = OCCUPIED
    occ_2d = occ_3d.any(axis=2).astype(np.uint8)
    return occ_2d, float(d["x_min"]), float(d["y_min"])


def v3_topdown(npy_path: Path) -> tuple[np.ndarray, float, float]:
    """V3 is already a 2D log-odds grid (ny × nx)."""
    grid_log = np.load(npy_path)                       # float32 (ny, nx)
    occ_2d   = (grid_log > 0).astype(np.uint8)
    return occ_2d, V3_X_MIN, V3_Y_MIN


def v5_topdown(npz_path: Path) -> tuple[np.ndarray, float, float]:
    """V5: build 2D grid from saved occupied world-coordinate points."""
    data  = np.load(npz_path)
    x_min = float(data["x_min"])
    y_min = float(data["y_min"])
    xs    = data["fine_x"]
    ys    = data["fine_y"]

    cols = np.round((xs - x_min) / PY_RES).astype(int)
    rows = np.round((ys - y_min) / PY_RES).astype(int)
    grid = np.zeros((int(rows.max()) + 1, int(cols.max()) + 1), dtype=np.uint8)
    grid[rows, cols] = OCCUPIED
    return grid, x_min, y_min


# ---------------------------------------------------------------------------
# Downsampling
# ---------------------------------------------------------------------------

def downsample_grid(py_grid: np.ndarray, scale: int) -> np.ndarray:
    """
    Reduce grid by integer scale via max-pool (occupied if ANY sub-cell occupied).
    scale=1 returns the grid unchanged (no downsampling for Option A).
    """
    if scale == 1:
        return py_grid
    ny, nx = py_grid.shape
    ny_pad = ny + (ny % scale)
    nx_pad = nx + (nx % scale)
    padded = np.zeros((ny_pad, nx_pad), dtype=np.uint8)
    padded[:ny, :nx] = py_grid
    return padded.reshape(ny_pad // scale, scale, nx_pad // scale, scale).max(axis=(1, 3))


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    py_ds: np.ndarray, py_x_min: float, py_y_min: float,
    gt_grid: np.ndarray, gt_x_min: float, gt_y_min: float,
    gt_res: float,
) -> dict:
    """
    Compare Python grid vs ground truth (both must be at gt_res resolution).
    Returns precision, recall, F1, Jaccard and cell counts.
    """
    col_offset = round((py_x_min - gt_x_min) / gt_res)
    row_offset = round((py_y_min - gt_y_min) / gt_res)
    py_ny, py_nx = py_ds.shape
    gt_ny, gt_nx = gt_grid.shape

    gt_r0 = max(0, row_offset)
    gt_c0 = max(0, col_offset)
    gt_r1 = min(gt_ny, row_offset + py_ny)
    gt_c1 = min(gt_nx, col_offset + py_nx)

    if gt_r0 >= gt_r1 or gt_c0 >= gt_c1:
        return {"error": "no overlap between Python map and OctoMap"}

    py_r0 = gt_r0 - row_offset
    py_c0 = gt_c0 - col_offset
    py_r1 = gt_r1 - row_offset
    py_c1 = gt_c1 - col_offset

    gt_overlap = gt_grid[gt_r0:gt_r1, gt_c0:gt_c1]
    py_overlap = py_ds[py_r0:py_r1, py_c0:py_c1]

    gt_occ = gt_overlap == OCCUPIED
    py_occ = py_overlap == OCCUPIED

    TP = int((gt_occ & py_occ).sum())
    FP = int((~gt_occ & py_occ).sum())
    FN = int((gt_occ & ~py_occ).sum())
    TN = int((~gt_occ & ~py_occ).sum())

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    jaccard   = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0.0

    return {
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "precision":            round(precision, 4),
        "recall":               round(recall, 4),
        "f1":                   round(f1, 4),
        "jaccard":              round(jaccard, 4),
        "gt_occupied_cells":    int(gt_occ.sum()),
        "py_occupied_cells":    int(py_occ.sum()),
        "overlap_region_cells": int((gt_r1 - gt_r0) * (gt_c1 - gt_c0)),
        "_gt_overlap":  gt_overlap,
        "_py_overlap":  py_overlap,
    }


# ---------------------------------------------------------------------------
# Shared loader registry
# ---------------------------------------------------------------------------

def load_all_implementations() -> dict:
    """Load all Python implementations once. Returns {name: (grid, x_min, y_min)} or error dict."""
    specs = {
        "V1 Dense (0.05m)":  (OUT_DIR / "checkpoint.npz",
                               lambda: v1_dense_topdown(OUT_DIR / "checkpoint.npz")),
        "V1 Sparse (0.05m)": (OUT_DIR / "sparse_checkpoint.npz",
                               lambda: v1_sparse_topdown(OUT_DIR / "sparse_checkpoint.npz",
                                                         OUT_DIR / "checkpoint.npz")),
        "V3 (0.05m)":        (OUT_DIR / "v3_map.npy",
                               lambda: v3_topdown(OUT_DIR / "v3_map.npy")),
        "V5 (0.05m)":        (OUT_DIR / "v5_occupied.npz",
                               lambda: v5_topdown(OUT_DIR / "v5_occupied.npz")),
    }
    out = {}
    for name, (path, loader) in specs.items():
        if not path.exists():
            print(f"  SKIP {name}: {path.name} not found")
            out[name] = {"error": f"{path.name} not found"}
            continue
        try:
            grid, x_min, y_min = loader()
            out[name] = (grid, x_min, y_min)
            print(f"  Loaded {name}: grid={grid.shape}  "
                  f"origin=({x_min:.2f},{y_min:.2f})  occ={grid.sum():,}")
        except Exception as e:
            print(f"  ERROR loading {name}: {e}")
            out[name] = {"error": str(e)}
    return out


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def write_report(
    results_a: dict | None,
    results_b: dict,
    gt_a_path: Path | None,
    gt_b_path: Path,
) -> str:
    W = 108
    lines = []

    def hdr(title: str):
        lines.append("")
        lines.append("=" * W)
        lines.append(f"  {title}")
        lines.append("=" * W)

    def results_table(results: dict):
        header = (
            f"  {'Implementation':<22} {'Precision':>10} {'Recall':>8} "
            f"{'F1':>8} {'Jaccard':>9} {'GT cells':>9} {'Py cells':>9} "
            f"{'TP':>8} {'FP':>8} {'FN':>8}"
        )
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for name, m in results.items():
            if "error" in m:
                lines.append(f"  {name:<22}  ERROR: {m['error']}")
                continue
            lines.append(
                f"  {name:<22} "
                f"{m['precision']:>10.4f} "
                f"{m['recall']:>8.4f} "
                f"{m['f1']:>8.4f} "
                f"{m['jaccard']:>9.4f} "
                f"{m['gt_occupied_cells']:>9,} "
                f"{m['py_occupied_cells']:>9,} "
                f"{m['TP']:>8,} "
                f"{m['FP']:>8,} "
                f"{m['FN']:>8,}"
            )

    hdr("MAP ACCURACY EVALUATION — Python Implementations vs C++ OctoMap Ground Truth")
    lines.append("  NOTE: V2 (Sliding Window) excluded — only one partial tile persisted to disk.")
    lines.append("        Full map state is not recoverable without re-running the pipeline.")

    # --- Option A ---
    hdr("OPTION A — Same-resolution comparison (0.05 m vs 0.05 m)")
    if results_a is None:
        lines.append(f"  SKIPPED — outputs/octomap_checkpoint.bt not found.")
        lines.append("  To enable: run compare_octomap.py to generate octomap_checkpoint.bt.")
    else:
        lines.append(f"  Ground truth : {gt_a_path.name}  (OctoMap Python bindings, compare_octomap.py)")
        lines.append(f"  GT resolution: {PY_RES}m — same as Python versions, NO downsampling required")
        lines.append(f"  Metric basis : 2D top-down occupied cell classification at {PY_RES}m")
        lines.append(f"  Advantage    : apples-to-apples — same bag, same resolution, same log-odds parameters")
        lines.append("")
        results_table(results_a)

    # --- Option B ---
    hdr("OPTION B — Standard-resolution comparison (Python 0.05 m downsampled → 0.1 m GT)")
    lines.append(f"  Ground truth : {gt_b_path.name}  (OctoMap C++ v1.9.x, graph2tree.exe)")
    lines.append(f"  GT resolution: {GT_RES_B}m — OctoMap default / robotics convention")
    lines.append(f"  Py resolution: {PY_RES}m — downsampled to {GT_RES_B}m (2×2 max-pool) for comparison")
    lines.append(f"  Metric basis : 2D top-down occupied cell classification at {GT_RES_B}m")
    lines.append(f"  Advantage    : compares at the standard navigation scale (Hornung et al. 2013)")
    lines.append("")
    results_table(results_b)

    hdr("INTERPRETATION")
    lines.append("  Precision: fraction of a Python implementation's occupied predictions confirmed by GT.")
    lines.append("             Low precision = too many false walls / spurious obstacles.")
    lines.append("  Recall   : fraction of GT occupied cells that Python detects.")
    lines.append("             Low recall = missed walls / gaps in coverage.")
    lines.append("  F1       : balanced score (harmonic mean). Best single-number comparison.")
    lines.append("  Jaccard  : stricter set-overlap metric (intersection / union).")
    lines.append("")
    lines.append("  LIMITATION (both options): GT only encodes occupied voxels.")
    lines.append("  Free and unobserved cells are both coded 0 in the GT grid, so FP may")
    lines.append("  include cells in regions the GT scan never visited.")
    lines.append("")
    lines.append("  OctoMap C++ is treated as ground truth because it uses exact Bresenham 3D")
    lines.append("  ray traversal (visits every voxel on every ray) with native octree pruning,")
    lines.append("  the established robotics standard (Hornung et al., AuRo 2013).")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_bar_chart(results: dict, out_path: Path, title_suffix: str = ""):
    names   = [n for n, m in results.items() if "error" not in m]
    metrics_map = {k: [results[n][k] for n in names]
                   for k in ("precision", "recall", "f1", "jaccard")}
    colors  = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    labels  = ["Precision", "Recall", "F1", "Jaccard"]

    x = np.arange(len(names))
    w = 0.18
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(
        f"Map Accuracy vs C++ OctoMap Ground Truth{title_suffix}",
        fontsize=13, fontweight="bold"
    )

    for i, (key, label, color) in enumerate(zip(metrics_map, labels, colors)):
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, metrics_map[key], w, label=label, color=color,
                      edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, metrics_map[key]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Score (0–1)")
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.axhline(1.0, color="grey", linewidth=0.5, linestyle="--")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_overlay_maps(results: dict, out_path: Path, title_suffix: str = ""):
    """TP/FP/FN overlay map per implementation."""
    valid = [(n, m) for n, m in results.items() if "error" not in m]
    n_cols = min(len(valid), 4)
    n_rows = (len(valid) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    if len(valid) == 1:
        axes = [[axes]]
    elif n_rows == 1:
        axes = [axes]

    fig.suptitle(
        f"TP / FP / FN Overlay Maps (vs C++ OctoMap Ground Truth){title_suffix}\n"
        "Black=correct occupied  |  Red=false positive  |  Cyan=missed (false negative)",
        fontsize=11, fontweight="bold"
    )

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["white", "black", "#FF4444", "#00BCD4"])

    def crop(arr):
        rows = np.where(arr.any(axis=1))[0]
        cols = np.where(arr.any(axis=0))[0]
        if len(rows) == 0 or len(cols) == 0:
            return arr
        return arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    for idx, (name, m) in enumerate(valid):
        r, c = divmod(idx, n_cols)
        ax   = axes[r][c]

        gt_occ = m["_gt_overlap"] == OCCUPIED
        py_occ = m["_py_overlap"] == OCCUPIED

        overlay = np.zeros(gt_occ.shape, dtype=np.uint8)
        overlay[gt_occ & py_occ]   = 1  # TP — black
        overlay[~gt_occ & py_occ]  = 2  # FP — red
        overlay[gt_occ & ~py_occ]  = 3  # FN — cyan

        ax.imshow(np.flipud(crop(overlay)), cmap=cmap, vmin=0, vmax=3,
                  interpolation="nearest")
        ax.set_title(
            f"{name}\nP={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}",
            fontsize=9
        )
        ax.set_axis_off()

    for idx in range(len(valid), n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r][c].set_visible(False)

    patches = [
        mpatches.Patch(color="black",   label="True Positive (TP)"),
        mpatches.Patch(color="#FF4444", label="False Positive (FP) — over-mapped"),
        mpatches.Patch(color="#00BCD4", label="False Negative (FN) — missed"),
        mpatches.Patch(color="white",   label="True Negative (TN) — correctly free"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=9,
               framealpha=0.9, bbox_to_anchor=(0.5, 0.0))
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("MAP ACCURACY EVALUATION")
    print("  Option A: 0.05 m same-resolution (OctoMap BT)")
    print("  Option B: 0.1 m standard-resolution (OctoMap PCD)")
    print("=" * 60)

    # -- Load all Python implementations once --
    print("\nLoading Python implementations...")
    py_impls = load_all_implementations()

    # ------------------------------------------------------------------ #
    # Option A — 0.05 m ground truth (OctoMap Python bindings .bt file)  #
    # ------------------------------------------------------------------ #
    bt_path = OUT_DIR / "octomap_checkpoint.bt"
    results_a: dict | None = None
    gt_a_path: Path | None = None

    if not bt_path.exists():
        print(f"\nOption A SKIPPED: {bt_path.name} not found.")
        print("  → Run compare_octomap.py first to generate it.")
    else:
        print(f"\n--- Option A: loading ground truth from {bt_path.name} ---")
        try:
            gt_a_grid, gt_a_x, gt_a_y, gt_a_res = load_octomap_bt_gt(bt_path)
            print(f"  GT grid: {gt_a_grid.shape}  origin=({gt_a_x:.2f},{gt_a_y:.2f})  res={gt_a_res}m")
            print(f"  GT occupied cells: {gt_a_grid.sum():,}")
            gt_a_path = bt_path
        except Exception as e:
            print(f"  ERROR loading BT: {e}")
            gt_a_path = None

        if gt_a_path is not None:
            results_a = {}
            # scale=1 when both grids are at PY_RES (no downsampling needed)
            ds_scale = 1 if abs(gt_a_res - PY_RES) < 1e-6 else round(gt_a_res / PY_RES)

            for name, impl in py_impls.items():
                if isinstance(impl, dict):
                    results_a[name] = impl
                    continue
                py_grid, py_x_min, py_y_min = impl
                py_ds = downsample_grid(py_grid, ds_scale)
                m = compute_metrics(py_ds, py_x_min, py_y_min,
                                    gt_a_grid, gt_a_x, gt_a_y, gt_a_res)
                results_a[name] = m
                if "error" not in m:
                    print(f"  {name}: P={m['precision']:.4f}  R={m['recall']:.4f}  "
                          f"F1={m['f1']:.4f}  J={m['jaccard']:.4f}")
                else:
                    print(f"  {name}: ERROR — {m['error']}")

    # ------------------------------------------------------------------ #
    # Option B — 0.1 m ground truth (C++ OctoMap PCD)                    #
    # ------------------------------------------------------------------ #
    pcd_path = OUT_DIR / "thesis_tree_readable.pcd"
    print(f"\n--- Option B: loading ground truth from {pcd_path.name} ---")
    gt_b_grid, gt_b_x, gt_b_y, gt_b_res = load_octomap_pcd_gt(pcd_path)
    print(f"  GT grid: {gt_b_grid.shape}  origin=({gt_b_x:.2f},{gt_b_y:.2f})  res={gt_b_res}m")
    print(f"  GT occupied cells: {gt_b_grid.sum():,}")

    results_b: dict = {}
    ds_scale_b = round(gt_b_res / PY_RES)   # 0.1 / 0.05 = 2

    for name, impl in py_impls.items():
        if isinstance(impl, dict):
            results_b[name] = impl
            continue
        py_grid, py_x_min, py_y_min = impl
        py_ds = downsample_grid(py_grid, ds_scale_b)
        m = compute_metrics(py_ds, py_x_min, py_y_min,
                            gt_b_grid, gt_b_x, gt_b_y, gt_b_res)
        results_b[name] = m
        if "error" not in m:
            print(f"  {name}: P={m['precision']:.4f}  R={m['recall']:.4f}  "
                  f"F1={m['f1']:.4f}  J={m['jaccard']:.4f}")
        else:
            print(f"  {name}: ERROR — {m['error']}")

    # ------------------------------------------------------------------ #
    # Report                                                               #
    # ------------------------------------------------------------------ #
    report = write_report(results_a, results_b, gt_a_path, pcd_path)
    report_path = REPORTS_DIR / "accuracy_report.txt"
    report_path.write_text(report)
    print(f"\nSaved {report_path}")
    print(report)

    # ------------------------------------------------------------------ #
    # Charts                                                               #
    # ------------------------------------------------------------------ #
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if results_a:
        valid_a = {k: v for k, v in results_a.items() if "error" not in v}
        if valid_a:
            plot_bar_chart(valid_a,    OUT_DIR / "accuracy_comparison_A.png",
                           "\n(Option A — 0.05 m same-resolution, no downsampling)")
            plot_overlay_maps(valid_a, OUT_DIR / "accuracy_overlay_A.png",
                              "\n(Option A — 0.05 m same-resolution, no downsampling)")

    valid_b = {k: v for k, v in results_b.items() if "error" not in v}
    if valid_b:
        plot_bar_chart(valid_b,    OUT_DIR / "accuracy_comparison_B.png",
                       "\n(Option B — Python 0.05 m downsampled → 0.1 m GT)")
        plot_overlay_maps(valid_b, OUT_DIR / "accuracy_overlay_B.png",
                          "\n(Option B — Python 0.05 m downsampled → 0.1 m GT)")

    print("\nDone. Generated:")
    print(f"  {report_path}")
    if results_a:
        print(f"  {OUT_DIR}/accuracy_comparison_A.png")
        print(f"  {OUT_DIR}/accuracy_overlay_A.png")
    print(f"  {OUT_DIR}/accuracy_comparison_B.png")
    print(f"  {OUT_DIR}/accuracy_overlay_B.png")


if __name__ == "__main__":
    main()
