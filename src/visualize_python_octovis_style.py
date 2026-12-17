"""
Octovis-style visualisation of the Python dense-grid occupancy map.

Why the Python PNG looks worse than octovis
-------------------------------------------
The default Python renders (occupancy_grid.png) show:
  - White  = free space (ray swept through here)
  - Black  = occupied
  - Grey   = unknown / never observed

octovis does the opposite: it shows ONLY occupied voxels as 3D coloured
cubes; free space is transparent and invisible.  So the "white fan"
artefacts you see in the Python PNG are real, correct free-space sweeps
from LiDAR rays shooting through open doorways/corridors -- they just
disappear in octovis because octovis never renders free space at all.

This script replicates the octovis approach from the Python checkpoint:
  1. Extract occupied voxels + their world (x, y, z) coordinates
  2. Render top-down floor-plan + 3D scatter coloured by Z -- same style
     as octomap_cpp_map_views.png (dark background, plasma colormap)
  3. Also produce a direct side-by-side with the C++ PCD for comparison.

Usage (from project root, venv active):
    python src/visualize_python_octovis_style.py
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3D projection)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_DIR = Path(os.environ.get("OUT_DIR", str(PROJECT_ROOT / "outputs")))

CKPT_PATH   = OUT_DIR / "checkpoint.npz"
CPP_PCD     = OUT_DIR / "thesis_tree_readable.pcd"
OUT_PYTHON  = OUT_DIR / "python_octovis_style.png"
OUT_COMPARE = OUT_DIR / "python_vs_cpp_octovis_style.png"

# Grid parameters (must match build_occupancy_grid.py)
RESOLUTION   = 0.05
Z_RESOLUTION = 0.05
HEIGHT_MIN   = 0.05


# ---------------------------------------------------------------------------
# Load occupied voxels from the Python dense checkpoint
# ---------------------------------------------------------------------------

def load_python_occupied(ckpt_path: Path):
    print(f"Loading Python checkpoint: {ckpt_path.name}")
    ckpt = np.load(ckpt_path)
    log_odds = ckpt["log_odds"]
    observed = ckpt["observed"]
    x_min    = float(ckpt["x_min"])
    y_min    = float(ckpt["y_min"])
    n_rows, n_cols, n_layers = log_odds.shape

    # Classify: occupied = observed AND log_odds > 0
    occ_mask = observed & (log_odds > 0)
    rows, cols, layers = np.where(occ_mask)

    # Convert voxel indices back to world coordinates (cell centre)
    x = x_min + (cols  + 0.5) * RESOLUTION
    y = y_min + (rows  + 0.5) * RESOLUTION
    z = HEIGHT_MIN + (layers + 0.5) * Z_RESOLUTION

    print(f"  Occupied voxels: {len(x):,}")
    print(f"  X: [{x.min():.2f}, {x.max():.2f}]  "
          f"Y: [{y.min():.2f}, {y.max():.2f}]  "
          f"Z: [{z.min():.2f}, {z.max():.2f}] m")
    return x, y, z


# ---------------------------------------------------------------------------
# Load occupied voxels from C++ PCD
# ---------------------------------------------------------------------------

def load_cpp_pcd(path: Path):
    if not path.exists():
        return None, None, None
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
    if not pts:
        return None, None, None
    arr = np.array(pts)
    return arr[:, 0], arr[:, 1], arr[:, 2]


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

DARK_BG   = "#1a1a2e"
PANEL_BG  = "#0f0f1a"
TICK_CLR  = "#aaaaaa"
SPINE_CLR = "#444466"
TITLE_KW  = dict(color="white", fontsize=12, fontweight="bold", pad=8)
LABEL_KW  = dict(color="#aaaaaa", fontsize=9)


def _style_ax2d(ax, title):
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, **TITLE_KW)
    ax.tick_params(colors=TICK_CLR)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_CLR)


def _colorbar(sc, ax, label):
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(label, color=TICK_CLR, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=TICK_CLR)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=TICK_CLR)


def _scatter_topdown(ax, x, y, z, title, s=1.5):
    _style_ax2d(ax, title)
    sc = ax.scatter(x, y, c=z, cmap="plasma", s=s, alpha=0.8, linewidths=0)
    _colorbar(sc, ax, "Height (m)")
    ax.set_xlabel("X (m)", **LABEL_KW)
    ax.set_ylabel("Y (m)", **LABEL_KW)
    ax.set_aspect("equal")


def _scatter_3d(ax, x, y, z, title, max_pts=12000):
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, **TITLE_KW)
    step = max(1, len(x) // max_pts)
    sc = ax.scatter(x[::step], y[::step], z[::step],
                    c=z[::step], cmap="plasma", s=1.5, alpha=0.6, linewidths=0)
    ax.set_xlabel("X (m)", **LABEL_KW)
    ax.set_ylabel("Y (m)", **LABEL_KW)
    ax.set_zlabel("Z (m)", **LABEL_KW)
    ax.tick_params(colors=TICK_CLR)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor(SPINE_CLR)
    ax.view_init(elev=35, azim=-60)


# ---------------------------------------------------------------------------
# Plot 1: Python-only octovis-style (4 panels, same layout as C++ version)
# ---------------------------------------------------------------------------

def plot_python_octovis(x, y, z, out_path: Path):
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor(DARK_BG)

    # Top-down
    ax1 = fig.add_subplot(2, 2, 1)
    _scatter_topdown(ax1, x, y, z, "Top-Down View (Floor Plan — occupied only)")

    # 3D
    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    _scatter_3d(ax2, x, y, z, "3D Occupancy Map (occupied only)")

    # Side view X-Z
    ax3 = fig.add_subplot(2, 2, 3)
    _style_ax2d(ax3, "Side View (X–Z, coloured by Y depth)")
    sc3 = ax3.scatter(x, z, c=y, cmap="viridis", s=1.2, alpha=0.6, linewidths=0)
    _colorbar(sc3, ax3, "Y depth (m)")
    ax3.set_xlabel("X (m)", **LABEL_KW)
    ax3.set_ylabel("Z height (m)", **LABEL_KW)

    # Height histogram
    ax4 = fig.add_subplot(2, 2, 4)
    _style_ax2d(ax4, "Voxel Height Distribution")
    ax4.hist(z, bins=40, color="#7b68ee", edgecolor="none", alpha=0.85)
    ax4.axvline(z.mean(), color="#ff6b6b", lw=1.5, ls="--",
                label=f"mean {z.mean():.2f} m")
    ax4.set_xlabel("Z height (m)", **LABEL_KW)
    ax4.set_ylabel("Voxel count", **LABEL_KW)
    ax4.legend(facecolor=DARK_BG, edgecolor=SPINE_CLR, labelcolor="white", fontsize=9)

    stats = (f"Python dense grid (build_occupancy_grid.py)  |  "
             f"resolution: {RESOLUTION}m  |  {len(x):,} occupied voxels  |  "
             f"height band: {HEIGHT_MIN}–1.40 m  |  "
             f"{x.max()-x.min():.1f} × {y.max()-y.min():.1f} × {z.max()-z.min():.2f} m³")
    fig.text(0.5, 0.01, stats, ha="center", color="#888899", fontsize=9)
    plt.suptitle("3D Occupancy Map — Python Implementation (octovis-style)",
                 color="white", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Plot 2: Direct comparison side-by-side (Python vs C++)
# ---------------------------------------------------------------------------

def plot_comparison(px, py, pz, cx, cy, cz, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    fig.patch.set_facecolor(DARK_BG)

    _scatter_topdown(axes[0], px, py, pz,
                     f"Python Dense Grid (0.05m res.)\n{len(px):,} occupied voxels",
                     s=1.2)
    axes[0].set_xlabel("X (m)", **LABEL_KW)
    axes[0].set_ylabel("Y (m)", **LABEL_KW)

    if cx is not None:
        _scatter_topdown(axes[1], cx, cy, cz,
                         f"C++ OctoMap / graph2tree.exe (0.1m res.)\n{len(cx):,} occupied leaves",
                         s=2.0)
        axes[1].set_xlabel("X (m)", **LABEL_KW)
        axes[1].set_ylabel("Y (m)", **LABEL_KW)
    else:
        axes[1].set_visible(False)

    fig.suptitle(
        "Occupied-Voxels-Only Comparison (octovis style)\n"
        "Same bag · same filters · same subsampling — only resolution differs",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )
    fig.text(
        0.5, -0.02,
        "Both panels show occupied voxels only (free space hidden, exactly as octovis does).\n"
        "Resolution difference (0.05m vs 0.1m) accounts for the finer grain on the left.",
        ha="center", color="#888899", fontsize=9
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not CKPT_PATH.exists():
        print(f"ERROR: {CKPT_PATH} not found — run src/run_full_pipeline.py first.")
        return

    px, py, pz = load_python_occupied(CKPT_PATH)

    print("\nGenerating Python octovis-style 4-panel view ...")
    plot_python_octovis(px, py, pz, OUT_PYTHON)

    print("\nLoading C++ PCD for comparison ...")
    cx, cy, cz = load_cpp_pcd(CPP_PCD)
    if cx is not None:
        print(f"  C++ occupied voxels: {len(cx):,}")
    else:
        print(f"  {CPP_PCD.name} not found — comparison will show Python only.")

    print("\nGenerating side-by-side comparison ...")
    plot_comparison(px, py, pz, cx, cy, cz, OUT_COMPARE)

    print("\nDone.")
    print(f"  {OUT_PYTHON}")
    print(f"  {OUT_COMPARE}")
    print()
    print("KEY INSIGHT — why octovis looks cleaner:")
    print("  octovis renders ONLY occupied voxels (free space = transparent).")
    print("  The Python PNGs painted free space white, making ray-sweep")
    print("  'fans' visible. The underlying map data is identical.")


if __name__ == "__main__":
    main()
