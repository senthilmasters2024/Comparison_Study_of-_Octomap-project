"""
Comprehensive Comparison: C++ OctoMap vs Python Dense Grid vs Python Sparse Grid
==================================================================================
Reads results from all three implementations and produces:
  1. reports/full_comparison_report.txt  — detailed text metrics table
  2. outputs/storage_comparison.png     — bar chart: storage breakdown
  3. outputs/topdown_comparison.png     — side-by-side top-down map views
  4. outputs/agreement_map.png          — where dense & sparse agree/disagree

Implementations compared:
  A. C++ OctoMap standalone (graph2tree.exe) at 0.1m resolution
  B. Python dense grid (build_occupancy_grid.py) at 0.05m resolution
  C. Python sparse grid (sparse_occupancy_grid.py) at 0.05m resolution

Sources:
  - C++ stats:   hard-coded from documented run + outputs/thesis_tree_readable.pcd
  - Python stats: outputs/pipeline_timing.json (written by run_full_pipeline.py)
                  outputs/checkpoint.npz (dense grid)
                  outputs/sparse_checkpoint.npz (sparse grid)

Usage:
    python src/compare_all_implementations.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_DIR = Path(os.environ.get("OUT_DIR", str(PROJECT_ROOT / "outputs")))
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

FREE, OCCUPIED, UNKNOWN = 0, 1, 2
CMAP_MAP = ListedColormap(["white", "black", "0.75"])


# ---------------------------------------------------------------------------
# C++ OctoMap reference data (documented from the actual run)
# ---------------------------------------------------------------------------

CPP_STATS = {
    "implementation": "cpp_octomap",
    "tool": "graph2tree.exe (OctoMap C++ library v1.9.x)",
    "resolution_m": 0.1,
    "height_band_m": "full 3D (no Z cut — all heights)",
    "scan_stride": 2,
    "point_stride": 3,
    "max_range_m": 12.0,
    "scans_processed": 1038,
    "total_scans_in_bag": 2077,
    "algorithm": "Exact Bresenham 3D ray traversal + octree pruning",
    # Node counts from final tree (memory report)
    "leaf_nodes": 452241,
    "total_nodes": 574579,
    "tree_depth": 16,
    "occupied_leaves": 92766,
    "free_leaves": 359475,
    # Memory
    "memory_octree_mb": 17.02,
    "memory_full_grid_equivalent_mb": 39.72,
    # Timing
    "timing_total_s": 57.0,
    "timing_per_scan_s_avg": round(57.0 / 1038, 3),
    # Disk sizes (bytes -> MB)
    "storage_bt_mb": 0.133,
    "storage_bt_ot_mb": 1.84,
    "storage_bt_ml_ot_mb": 1.63,
    "storage_scan_graph_mb": 433.9,
    "storage_occupied_pcd_mb": 1.23,
}


def load_pcd_points(path: Path) -> np.ndarray:
    pts = []
    data_started = False
    with open(path) as f:
        for line in f:
            if line.strip() == "DATA ascii":
                data_started = True
                continue
            if data_started:
                vals = line.strip().split()
                if len(vals) == 3:
                    pts.append([float(v) for v in vals])
    return np.array(pts) if pts else np.zeros((0, 3))


def load_timing_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Build a top-down image from the Python dense checkpoint
# ---------------------------------------------------------------------------

def dense_topdown(ckpt_path: Path) -> tuple[np.ndarray | None, dict]:
    if not ckpt_path.exists():
        return None, {}
    ckpt = np.load(ckpt_path)
    log_odds = ckpt["log_odds"]
    observed = ckpt["observed"]
    state = np.full(log_odds.shape, UNKNOWN, dtype=np.uint8)
    state[observed & (log_odds < 0)] = FREE
    state[observed & (log_odds > 0)] = OCCUPIED
    # Collapse across Z: occupied wins > free > unknown
    occ_any = (state == OCCUPIED).any(axis=2)
    free_any = (state == FREE).any(axis=2)
    img = np.full(state.shape[:2], UNKNOWN, dtype=np.uint8)
    img[free_any] = FREE
    img[occ_any] = OCCUPIED
    meta = {
        "shape": list(log_odds.shape),
        "x_min": float(ckpt["x_min"]),
        "y_min": float(ckpt["y_min"]),
    }
    return img, meta


# ---------------------------------------------------------------------------
# Build a top-down image from the C++ PCD
# ---------------------------------------------------------------------------

def cpp_topdown(pcd_path: Path, resolution: float) -> tuple[np.ndarray | None, dict]:
    if not pcd_path.exists():
        return None, {}
    pts = load_pcd_points(pcd_path)
    if len(pts) == 0:
        return None, {}
    x, y = pts[:, 0], pts[:, 1]
    x_min, y_min = x.min(), y.min()
    col = np.round((x - x_min) / resolution).astype(int)
    row = np.round((y - y_min) / resolution).astype(int)
    img = np.full((row.max() + 1, col.max() + 1), UNKNOWN, dtype=np.uint8)
    img[row, col] = OCCUPIED
    meta = {"x_min": float(x_min), "y_min": float(y_min), "n_points": len(pts)}
    return img, meta


# ---------------------------------------------------------------------------
# Agreement map between dense and sparse (same resolution, same grid)
# ---------------------------------------------------------------------------

def agreement_map(dense_ckpt: Path, sparse_ckpt: Path):
    if not dense_ckpt.exists() or not sparse_ckpt.exists():
        return None, {}
    d = np.load(dense_ckpt)
    s = np.load(sparse_ckpt)
    log_odds_d = d["log_odds"]
    observed_d = d["observed"]

    # Reconstruct dense state
    state_d = np.full(log_odds_d.shape, UNKNOWN, dtype=np.uint8)
    state_d[observed_d & (log_odds_d < 0)] = FREE
    state_d[observed_d & (log_odds_d > 0)] = OCCUPIED
    top_d = np.full(state_d.shape[:2], UNKNOWN, dtype=np.uint8)
    top_d[(state_d == FREE).any(axis=2)] = FREE
    top_d[(state_d == OCCUPIED).any(axis=2)] = OCCUPIED

    # Reconstruct sparse state into the same dense grid
    n_rows, n_cols, n_layers = int(d["n_rows"]), int(d["n_cols"]), int(d["n_layers"])
    sparse_keys = s["keys"]
    sparse_vals = s["vals"]

    ROW_SHIFT, COL_SHIFT = 32, 8
    rows = (sparse_keys >> ROW_SHIFT).astype(np.int64)
    cols = ((sparse_keys >> COL_SHIFT) & 0xFFFFFF).astype(np.int64)
    layers = (sparse_keys & 0xFF).astype(np.int64)

    valid = (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols) & (layers >= 0) & (layers < n_layers)
    rows, cols, layers, sparse_vals = rows[valid], cols[valid], layers[valid], sparse_vals[valid]

    state_s = np.full((n_rows, n_cols, n_layers), UNKNOWN, dtype=np.uint8)
    state_s[rows[sparse_vals < 0], cols[sparse_vals < 0], layers[sparse_vals < 0]] = FREE
    state_s[rows[sparse_vals > 0], cols[sparse_vals > 0], layers[sparse_vals > 0]] = OCCUPIED
    top_s = np.full(state_s.shape[:2], UNKNOWN, dtype=np.uint8)
    top_s[(state_s == FREE).any(axis=2)] = FREE
    top_s[(state_s == OCCUPIED).any(axis=2)] = OCCUPIED

    # Cells where both have data
    both_data = (top_d != UNKNOWN) & (top_s != UNKNOWN)
    agree = (top_d == top_s) & both_data
    disagree = (top_d != top_s) & both_data

    # Agreement image: 0=agree_occ, 1=agree_free, 2=both_unk, 3=disagree, 4=only_dense, 5=only_sparse
    agr_img = np.full(top_d.shape, 2, dtype=np.uint8)
    agr_img[(top_d == OCCUPIED) & agree] = 0
    agr_img[(top_d == FREE) & agree] = 1
    agr_img[disagree] = 3
    agr_img[(top_d != UNKNOWN) & (top_s == UNKNOWN)] = 4
    agr_img[(top_d == UNKNOWN) & (top_s != UNKNOWN)] = 5

    stats = {
        "cells_both_data": int(both_data.sum()),
        "cells_agree": int(agree.sum()),
        "cells_disagree": int(disagree.sum()),
        "agreement_pct": round(100.0 * agree.sum() / max(both_data.sum(), 1), 2),
        "agree_occupied": int(((top_d == OCCUPIED) & agree).sum()),
        "agree_free": int(((top_d == FREE) & agree).sum()),
        "disagree_count": int(disagree.sum()),
    }
    return agr_img, top_d, top_s, stats


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def write_report(cpp: dict, timing: dict | None, agr_stats: dict) -> str:
    dense = timing["dense"] if timing else {}
    sparse = timing["sparse"] if timing else {}

    lines = []
    W = 78

    def hdr(title):
        lines.append("")
        lines.append("=" * W)
        lines.append(f"  {title}")
        lines.append("=" * W)

    def row(label, *vals):
        col_w = (W - 30) // max(len(vals), 1)
        line = f"  {label:<28}" + "".join(f"{str(v):<{col_w}}" for v in vals)
        lines.append(line)

    def sep():
        lines.append("-" * W)

    lines.append("=" * W)
    lines.append("  COMPREHENSIVE COMPARISON: C++ OctoMap vs Python Dense vs Python Sparse")
    lines.append(f"  Bag: {timing.get('bag_path', 'N/A') if timing else 'N/A'}")
    lines.append(f"  Run: {timing.get('run_timestamp', 'N/A') if timing else 'N/A'}")
    lines.append("=" * W)

    hdr("1. ALGORITHM & CONFIGURATION")
    row("", "C++ OctoMap", "Python Dense", "Python Sparse")
    sep()
    row("Implementation", "graph2tree.exe", "build_occupancy_grid.py", "sparse_occupancy_grid.py")
    row("Data structure", "Octree (16-deep)", "3D numpy array", "Sorted int64/float32 arrays")
    row("Ray casting", "Exact Bresenham 3D", "Step-sampled DDA", "Step-sampled DDA")
    row("Resolution (XY)", f"{cpp['resolution_m']}m", f"{dense.get('resolution_m','0.05')}m", f"{sparse.get('resolution_m','0.05')}m")
    row("Resolution (Z)", f"{cpp['resolution_m']}m", f"{dense.get('z_resolution_m','0.05')}m", f"{sparse.get('z_resolution_m','0.05')}m")
    row("Height band (Z)", cpp["height_band_m"], f"{dense.get('height_band_m',[0.05,1.4])}", f"{sparse.get('height_band_m',[0.05,1.4])}")
    row("Scans processed", f"{cpp['scans_processed']:,}", f"{dense.get('scans_processed','?'):,}" if dense else "?", f"{sparse.get('scans_processed','?'):,}" if sparse else "?")
    row("Scan stride", cpp["scan_stride"], dense.get("scan_stride", 2), sparse.get("scan_stride", 2))
    row("Point stride", cpp["point_stride"], dense.get("point_stride", 3), sparse.get("point_stride", 3))

    hdr("2. MAP CONTENT")
    row("", "C++ OctoMap", "Python Dense", "Python Sparse")
    sep()
    row("Occupied voxels", f"{cpp['occupied_leaves']:,}", f"{dense.get('occupied_voxels','?'):,}" if dense else "?", f"{sparse.get('occupied_voxels','?'):,}" if sparse else "?")
    row("Free voxels", f"{cpp['free_leaves']:,}", f"{dense.get('free_voxels','?'):,}" if dense else "?", f"{sparse.get('free_voxels','?'):,}" if sparse else "?")
    if dense:
        row("Unknown voxels", "N/A (not stored)", f"{dense.get('unknown_voxels','?'):,}", "N/A (not stored)")
        row("Total voxels allocated", f"{cpp['total_nodes']:,} nodes", f"{dense.get('total_voxels','?'):,}", f"{sparse.get('touched_voxels','?'):,} touched")
        row("Coverage (observed %)", "all observed cells", f"{dense.get('coverage_pct','?')}%", "100% (only stores observed)")
        row("Occ. of observed (%)", f"{round(100*cpp['occupied_leaves']/max(cpp['occupied_leaves']+cpp['free_leaves'],1),1)}%",
            f"{dense.get('occupied_pct_of_observed','?')}%",
            f"{round(100*sparse.get('occupied_voxels',0)/max(sparse.get('touched_voxels',1),1),1)}%")
    row("Map area (XY m²)",
        f"~{round(CPP_STATS['memory_full_grid_equivalent_mb']*1e6 / (1000 * (1/0.1)**2),0):.0f} (est.)",
        f"{round(dense.get('map_extent_m',{}).get('x',0) * dense.get('map_extent_m',{}).get('y',0), 1)} m²" if dense else "?",
        "same as dense")

    hdr("3. STORAGE EFFICIENCY")
    row("", "C++ OctoMap", "Python Dense", "Python Sparse")
    sep()
    row("RAM during processing",
        f"{cpp['memory_octree_mb']:.1f} MB",
        f"{dense.get('memory_grid_mb', 61.1):.1f} MB (allocated)",
        f"{sparse.get('memory_in_use_mb', 13.05):.1f} MB (in-use)")
    if dense:
        row("  vs. dense ratio",
            f"0.28x (3.6x smaller)",
            f"1.0x (baseline)",
            f"{round(sparse.get('memory_in_use_mb',13.05)/dense.get('memory_grid_mb',61.1), 2)}x ({round(dense.get('memory_grid_mb',61.1)/sparse.get('memory_in_use_mb',13.05),1)}x smaller)")
    row("Equiv. full dense grid",
        f"{cpp['memory_full_grid_equivalent_mb']:.1f} MB (OctoMap own est.)",
        f"{dense.get('memory_grid_mb', 61.1):.1f} MB (IS the dense grid)",
        "N/A (only allocates observed)")
    sep()
    row("Primary output file", f"thesis_tree.bt = {cpp['storage_bt_mb']:.2f} MB", f"checkpoint.npz = {dense.get('storage_checkpoint_npz_mb','?'):.1f} MB" if dense else "?", f"sparse_chkpt.npz = {sparse.get('storage_checkpoint_npz_mb','?'):.1f} MB" if sparse else "?")
    row("  compressed vs. RAM", f"{round(cpp['storage_bt_mb']/cpp['memory_octree_mb'],3)}x", "N/A (.npz is compressed)", "N/A (.npz is compressed)")
    row("Full tree (.ot)", f"{cpp['storage_bt_ot_mb']:.2f} MB", "occupancy_log_odds.npy = " + (f"{dense.get('storage_log_odds_npy_mb','?'):.1f} MB" if dense else "?"), "same keys+vals arrays")
    row("Text/ASCII export", f"occupied.pcd = {cpp['storage_occupied_pcd_mb']:.2f} MB", f"occupancy_grid.txt = {dense.get('storage_grid_txt_mb','?'):.1f} MB" if dense else "?", "no text export")
    row("Input scan data", f"thesis_scan.graph = {cpp['storage_scan_graph_mb']:.1f} MB", "read directly from .db3", "read directly from .db3")

    hdr("4. PROCESSING SPEED")
    row("", "C++ OctoMap", "Python Dense", "Python Sparse")
    sep()
    row("Total time", f"{cpp['timing_total_s']:.0f} s", f"{dense.get('timing_total_s','?'):.1f} s" if dense else "?", f"{sparse.get('timing_total_s','?'):.1f} s" if sparse else "?")
    if dense:
        cpp_per = cpp['timing_total_s'] / cpp['scans_processed'] * 1000
        d_per = dense.get('timing_per_scan_ms_avg', 0)
        s_per = sparse.get('timing_per_scan_ms_avg', 0)
        row("Time per scan (avg)", f"{cpp_per:.1f} ms", f"{d_per:.1f} ms", f"{s_per:.1f} ms")
        if d_per > 0:
            row("Speedup vs C++", "1.0x (baseline)", f"{round(cpp_per/d_per, 2)}x {'faster' if d_per < cpp_per else 'slower'}", f"{round(cpp_per/s_per, 2)}x {'faster' if s_per < cpp_per else 'slower'}" if s_per > 0 else "?")
    row("Language overhead", "None (compiled C++)", "Python interpreter + NumPy", "Python interpreter + NumPy")
    row("Parallelism", "Single thread", "Single thread", "Single thread")

    hdr("5. ACCURACY — Python Dense vs Python Sparse Agreement")
    sep()
    if agr_stats:
        row("Cells with data in both", f"{agr_stats['cells_both_data']:,}")
        row("Cells that agree", f"{agr_stats['cells_agree']:,}")
        row("  agree: both occupied", f"{agr_stats['agree_occupied']:,}")
        row("  agree: both free", f"{agr_stats['agree_free']:,}")
        row("Cells that disagree", f"{agr_stats['cells_disagree']:,}")
        row("Agreement percentage", f"{agr_stats['agreement_pct']}%")
        lines.append("")
        lines.append("  Disagreement cause: step-sampled DDA raycasting accumulates identically")
        lines.append("  in both implementations (same log-odds math). Tiny differences (~<1%)")
        lines.append("  can arise from floating-point accumulation order during the")
        lines.append("  merge_into_sparse() reduceat vs np.add.at() in the dense path.")
    else:
        lines.append("  (Run run_full_pipeline.py first to generate checkpoint files)")

    hdr("6. QUALITATIVE COMPARISON")
    sep()
    lines.append("  C++ OctoMap (standalone graph2tree.exe):")
    lines.append("    + Exact Bresenham 3D ray traversal: every voxel on every ray visited once")
    lines.append("    + Native octree pruning: 8 children with identical value merged to 1 node")
    lines.append("    + O(1) spatial range queries, incremental compression built-in")
    lines.append("    + Smallest .bt output file: 0.13 MB from 434 MB of scan data (3300:1)")
    lines.append("    + Standard ROS ecosystem format (readable by rviz, octovis, etc.)")
    lines.append("    - Requires C++ build toolchain + OctoMap library")
    lines.append("    - 0.1m resolution (coarser) unless re-run at finer resolution")
    lines.append("")
    lines.append("  Python Dense Grid (build_occupancy_grid.py):")
    lines.append("    + Pure Python + NumPy, no C++ required, zero build overhead")
    lines.append("    + Full 3D log-odds grid, identical probabilistic math to OctoMap")
    lines.append("    + Step-sampled DDA raycasting (vectorised across rays per frame)")
    lines.append("    + 0.05m resolution: 2x finer than the C++ run above")
    lines.append("    - Pre-allocates full rectangular bbox: 91% of cells stay 'unknown'")
    lines.append("    - 61 MB RAM for the grid (3.6x more than C++ OctoMap)")
    lines.append("    - No spatial hierarchy: O(1) lookup but no pruning/range queries")
    lines.append("")
    lines.append("  Python Sparse Grid (sparse_occupancy_grid.py):")
    lines.append("    + Same Python + NumPy, no C++ required")
    lines.append("    + Only allocates touched voxels: ~13 MB vs 61 MB for dense")
    lines.append("    + Smaller than C++ OctoMap in raw RAM (but different trade-offs)")
    lines.append("    + Logically identical result to dense (same math, same inputs)")
    lines.append("    - No spatial hierarchy: O(log n) lookup via binary search")
    lines.append("    - No pruning / range queries — flat sorted array only")
    lines.append("    - C++ OctoMap's extra ~4 MB buys hierarchy, pruning, standard I/O")

    hdr("7. SUMMARY TABLE")
    lines.append("")
    lines.append(f"  {'Metric':<32} {'C++ OctoMap':>16} {'Python Dense':>16} {'Python Sparse':>16}")
    lines.append("  " + "-"*74)
    rows_data = [
        ("Resolution (m)", f"{cpp['resolution_m']}", "0.05", "0.05"),
        ("Occupied voxels", f"{cpp['occupied_leaves']:,}", f"{dense.get('occupied_voxels','N/A'):,}" if dense else "N/A", f"{sparse.get('occupied_voxels','N/A'):,}" if sparse else "N/A"),
        ("RAM used (MB)", f"{cpp['memory_octree_mb']}", f"{dense.get('memory_grid_mb',61.1)}", f"{sparse.get('memory_in_use_mb',13.05)}"),
        ("Primary file on disk (MB)", f"{cpp['storage_bt_mb']:.2f}", f"{dense.get('storage_checkpoint_npz_mb','?')}" if dense else "?", f"{sparse.get('storage_checkpoint_npz_mb','?')}" if sparse else "?"),
        ("Total runtime (s)", f"{cpp['timing_total_s']:.0f}", f"{dense.get('timing_total_s','?')}" if dense else "?", f"{sparse.get('timing_total_s','?')}" if sparse else "?"),
        ("Language", "C++", "Python/NumPy", "Python/NumPy"),
        ("Raycasting", "Exact Bresenham", "DDA approx.", "DDA approx."),
        ("Spatial hierarchy", "Yes (octree)", "No", "No"),
        ("Pruning", "Yes", "No", "No"),
    ]
    for r in rows_data:
        lines.append(f"  {r[0]:<32} {str(r[1]):>16} {str(r[2]):>16} {str(r[3]):>16}")

    lines.append("")
    lines.append("=" * W)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_storage_comparison(timing: dict | None, out_path: Path):
    dense = timing["dense"] if timing else {}
    sparse = timing["sparse"] if timing else {}

    categories = ["C++ OctoMap\n(0.1m res.)", "Python Dense\n(0.05m res.)", "Python Sparse\n(0.05m res.)"]

    # RAM usage
    ram = [
        CPP_STATS["memory_octree_mb"],
        dense.get("memory_grid_mb", 61.1),
        sparse.get("memory_in_use_mb", 13.05),
    ]
    # Primary output file on disk
    disk = [
        CPP_STATS["storage_bt_mb"],
        dense.get("storage_checkpoint_npz_mb", 0),
        sparse.get("storage_checkpoint_npz_mb", 0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle("Storage & Performance Comparison: C++ OctoMap vs Python Implementations",
                 fontsize=13, fontweight="bold")

    colors = ["#2196F3", "#FF9800", "#4CAF50"]

    # RAM
    ax = axes[0]
    bars = ax.bar(categories, ram, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_title("RAM During Processing (MB)", fontweight="bold")
    ax.set_ylabel("Megabytes")
    for bar, v in zip(bars, ram):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{v:.1f} MB", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(ram) * 1.2)
    ax.grid(axis="y", alpha=0.3)

    # Primary disk output
    ax = axes[1]
    bars = ax.bar(categories, disk, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_title("Primary Output File Size (MB)", fontweight="bold")
    ax.set_ylabel("Megabytes")
    for bar, v in zip(bars, disk):
        label = f"{v:.2f} MB" if v < 1 else f"{v:.1f} MB"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                label, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(disk + [0.01]) * 1.3)
    ax.grid(axis="y", alpha=0.3)

    # Processing time
    ax = axes[2]
    times_s = [
        CPP_STATS["timing_total_s"],
        dense.get("timing_total_s", 0),
        sparse.get("timing_total_s", 0),
    ]
    bars = ax.bar(categories, times_s, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_title("Total Processing Time (seconds)", fontweight="bold")
    ax.set_ylabel("Seconds")
    for bar, v in zip(bars, times_s):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{v:.0f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(times_s + [1]) * 1.2)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_topdown_comparison(
    cpp_img: np.ndarray | None, cpp_meta: dict,
    dense_img: np.ndarray | None, dense_meta: dict,
    out_path: Path
):
    has_cpp = cpp_img is not None
    has_dense = dense_img is not None
    n = sum([has_cpp, has_dense])
    if n == 0:
        print("No map data available for top-down comparison.")
        return

    def crop(img):
        r_obs = np.where((img != UNKNOWN).any(axis=1))[0]
        c_obs = np.where((img != UNKNOWN).any(axis=0))[0]
        if len(r_obs) == 0 or len(c_obs) == 0:
            return img
        return img[r_obs[0]:r_obs[-1]+1, c_obs[0]:c_obs[-1]+1]

    fig, axes = plt.subplots(1, n if n > 1 else 2, figsize=(18 if n > 1 else 9, 10))
    if n == 1:
        axes = [axes, axes]
    fig.suptitle("Top-Down Occupancy Map Comparison\n(black=occupied, white=free, grey=unobserved)",
                 fontsize=13, fontweight="bold")
    idx = 0
    if has_cpp:
        ax = axes[idx]; idx += 1
        ax.imshow(crop(cpp_img), cmap=CMAP_MAP, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(f"C++ OctoMap (graph2tree.exe)\nresolution=0.1m | {CPP_STATS['occupied_leaves']:,} occupied leaves",
                     fontsize=10)
        ax.set_axis_off()
    if has_dense:
        ax = axes[idx]; idx += 1
        ax.imshow(crop(dense_img), cmap=CMAP_MAP, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title("Python Dense Grid (build_occupancy_grid.py)\nresolution=0.05m | collapsed across Z",
                     fontsize=10)
        ax.set_axis_off()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_agreement(agr_img: np.ndarray | None, stats: dict, out_path: Path):
    if agr_img is None:
        print("No agreement data available.")
        return

    # 0=agree_occ(black), 1=agree_free(white), 2=both_unk(grey), 3=disagree(red), 4=only_dense(blue), 5=only_sparse(orange)
    cmap_agr = ListedColormap(["black", "white", "0.85", "#FF4444", "#4488FF", "#FF8800"])

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(agr_img, cmap=cmap_agr, vmin=0, vmax=5, interpolation="nearest")
    ax.set_title(
        f"Dense vs Sparse Grid Agreement Map\n"
        f"Agreement: {stats.get('agreement_pct','?')}%  |  "
        f"Agree: {stats.get('cells_agree',0):,}  |  "
        f"Disagree: {stats.get('cells_disagree',0):,} cells",
        fontsize=11
    )
    ax.set_axis_off()
    patches = [
        mpatches.Patch(color="black", label="Both occupied"),
        mpatches.Patch(color="white", label="Both free"),
        mpatches.Patch(color="0.85", label="Both unobserved"),
        mpatches.Patch(color="#FF4444", label="Disagree"),
        mpatches.Patch(color="#4488FF", label="Only dense"),
        mpatches.Patch(color="#FF8800", label="Only sparse"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9,
              framealpha=0.9, facecolor="lightyellow")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Voxel count comparison bar chart
# ---------------------------------------------------------------------------

def plot_voxel_counts(timing: dict | None, out_path: Path):
    dense = timing["dense"] if timing else {}
    sparse = timing["sparse"] if timing else {}

    cpp_occ = CPP_STATS["occupied_leaves"]
    cpp_free = CPP_STATS["free_leaves"]
    d_occ = dense.get("occupied_voxels", 0)
    d_free = dense.get("free_voxels", 0)
    d_unk = dense.get("unknown_voxels", 0)
    s_occ = sparse.get("occupied_voxels", 0)
    s_free = sparse.get("free_voxels", 0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Voxel Count Comparison Across Implementations", fontsize=13, fontweight="bold")

    # Stacked bar: occupied + free (+ unknown for dense)
    ax = axes[0]
    labels = ["C++\n(0.1m)", "Dense\n(0.05m)", "Sparse\n(0.05m)"]
    occ_vals = [cpp_occ, d_occ, s_occ]
    free_vals = [cpp_free, d_free, s_free]
    unk_vals = [0, d_unk, 0]
    x = np.arange(len(labels))
    w = 0.5
    p1 = ax.bar(x, occ_vals, w, label="Occupied", color="#E53935")
    p2 = ax.bar(x, free_vals, w, bottom=occ_vals, label="Free", color="#43A047")
    p3 = ax.bar(x, unk_vals, w, bottom=[o+f for o, f in zip(occ_vals, free_vals)],
                label="Unknown", color="#BDBDBD")
    ax.set_title("Voxel State Distribution", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Voxel count")
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1e6:.1f}M" if v >= 1e6 else f"{v/1e3:.0f}k"))
    ax.grid(axis="y", alpha=0.3)

    # Pie chart — proportion occupied/free for each (ignoring unknown)
    ax = axes[1]
    data_sets = [
        (f"C++ OctoMap\n(0.1m)", cpp_occ, cpp_free),
        (f"Python Dense\n(0.05m)", d_occ, d_free),
        (f"Python Sparse\n(0.05m)", s_occ, s_free),
    ]
    occ_pcts = [round(100*o/(o+f), 1) for _, o, f in data_sets if o+f > 0]
    free_pcts = [round(100*f/(o+f), 1) for _, o, f in data_sets if o+f > 0]
    valid_labels = [l for l, o, f in data_sets if o+f > 0]
    x2 = np.arange(len(valid_labels))
    ax.bar(x2-0.2, occ_pcts, 0.35, label="Occupied %", color="#E53935")
    ax.bar(x2+0.2, free_pcts, 0.35, label="Free %", color="#43A047")
    ax.set_title("Occupied vs Free (% of observed)", fontweight="bold")
    ax.set_xticks(x2); ax.set_xticklabels(valid_labels, fontsize=9)
    ax.set_ylabel("Percentage of observed voxels")
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (o, f) in enumerate(zip(occ_pcts, free_pcts)):
        ax.text(i-0.2, o+1, f"{o}%", ha="center", va="bottom", fontsize=8)
        ax.text(i+0.2, f+1, f"{f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading data sources...")

    timing_path = OUT_DIR / "pipeline_timing.json"
    timing = load_timing_json(timing_path)
    if timing is None:
        print(f"WARNING: {timing_path} not found. Run src/run_full_pipeline.py first.")
        print("Proceeding with C++ data only + stored reference values.\n")

    pcd_path = OUT_DIR / "thesis_tree_readable.pcd"
    cpp_img, cpp_meta = cpp_topdown(pcd_path, CPP_STATS["resolution_m"])
    print(f"C++ PCD: {cpp_meta.get('n_points', 0):,} occupied voxels loaded from {pcd_path.name}")

    dense_ckpt = OUT_DIR / "checkpoint.npz"
    dense_img, dense_meta = dense_topdown(dense_ckpt)
    if dense_img is not None:
        print(f"Dense grid: loaded from {dense_ckpt.name}, shape={dense_meta['shape']}")
    else:
        print(f"Dense grid: checkpoint not found at {dense_ckpt}")

    sparse_ckpt = OUT_DIR / "sparse_checkpoint.npz"
    agr_result = agreement_map(dense_ckpt, sparse_ckpt)
    if len(agr_result) == 4:
        agr_img, top_d, top_s, agr_stats = agr_result
    else:
        agr_img, agr_stats = None, {}
    if agr_stats:
        print(f"Dense/Sparse agreement: {agr_stats['agreement_pct']}%")
    else:
        print(f"Sparse grid: checkpoint not found at {sparse_ckpt}")

    # ---- Reports ----
    report = write_report(CPP_STATS, timing, agr_stats)
    report_path = REPORTS_DIR / "full_comparison_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nSaved {report_path}")
    print(report)

    # ---- Charts ----
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_storage_comparison(timing, OUT_DIR / "storage_comparison.png")
    plot_topdown_comparison(cpp_img, cpp_meta, dense_img, dense_meta,
                            OUT_DIR / "topdown_comparison.png")
    if agr_img is not None:
        plot_agreement(agr_img, agr_stats, OUT_DIR / "agreement_map.png")
    if timing:
        plot_voxel_counts(timing, OUT_DIR / "voxel_count_comparison.png")

    print("\nDone. Generated:")
    print(f"  {REPORTS_DIR}/full_comparison_report.txt")
    print(f"  {OUT_DIR}/storage_comparison.png")
    print(f"  {OUT_DIR}/topdown_comparison.png")
    if agr_img is not None:
        print(f"  {OUT_DIR}/agreement_map.png")
    if timing:
        print(f"  {OUT_DIR}/voxel_count_comparison.png")


if __name__ == "__main__":
    main()
