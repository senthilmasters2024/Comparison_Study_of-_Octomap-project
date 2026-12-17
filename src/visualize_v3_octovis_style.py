"""
Octovis-style visualisation of the Version-3 2D occupancy map.

Four panels (dark background, plasma colourmap — matches existing octovis-style
outputs for v1/v2):

  1. Top-Down Floor Plan (occupied cells only, coloured by log-odds confidence)
  2. Full Occupancy Map  (free / unknown / occupied, robot trajectory overlaid)
  3. Log-Odds Value Distribution
  4. Free vs Occupied cell area breakdown

Usage (from project root, venv active):
    python src/visualize_v3_octovis_style.py
"""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize

# --- paths -------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_DIR      = Path(os.environ.get("OUT_DIR", str(PROJECT_ROOT / "outputs")))
BAG_PATH     = Path(os.environ.get("BAG_PATH", r"E:\my_thesis_run"))

V3_NPY   = OUT_DIR / "v3_map.npy"
V3_JSON  = OUT_DIR / "v3_timing.json"
OUT_PNG  = OUT_DIR / "v3_octovis_style.png"

# Must match version3/config.py
RESOLUTION = 0.05

# --- style constants (identical to the existing octovis-style scripts) --------
DARK_BG   = "#1a1a2e"
PANEL_BG  = "#0f0f1a"
TICK_CLR  = "#aaaaaa"
SPINE_CLR = "#444466"
TITLE_KW  = dict(color="white", fontsize=12, fontweight="bold", pad=8)
LABEL_KW  = dict(color="#aaaaaa", fontsize=9)


def _style_ax(ax, title):
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, **TITLE_KW)
    ax.tick_params(colors=TICK_CLR, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE_CLR)


def _colorbar(sc, ax, label):
    cb = plt.colorbar(sc, ax=ax, pad=0.02, fraction=0.035)
    cb.set_label(label, color=TICK_CLR, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=TICK_CLR, labelsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=TICK_CLR)


# --- load trajectory for overlay ---------------------------------------------

def load_trajectory():
    """Return (x, y) odom positions or (None, None) if bag unreachable."""
    try:
        sys.path.insert(0, str(SCRIPT_DIR))
        import build_occupancy_grid as bog
        from rosbags.highlevel import AnyReader
        from rosbags.typesys   import get_typestore, Stores
        typestore = get_typestore(Stores.ROS2_HUMBLE)
        with AnyReader([BAG_PATH], default_typestore=typestore) as reader:
            tf_conns = [c for c in reader.connections if c.topic == "/tf"]
            times, trans, _ = bog.load_trajectory(reader, tf_conns)
        return trans[:, 0], trans[:, 1]
    except Exception as e:
        print(f"  [trajectory] skipped ({e})")
        return None, None


# --- main --------------------------------------------------------------------

def main():
    if not V3_NPY.exists():
        print(f"ERROR: {V3_NPY} not found — run src/version3/run_pipeline_v3.py first.")
        return

    # Load log-odds grid
    grid = np.load(str(V3_NPY))           # (ny, nx) float32
    ny, nx = grid.shape

    # Reconstruct world bounds from v3_timing.json if available
    x_min = y_min = None
    if V3_JSON.exists():
        import json
        with open(V3_JSON) as f:
            meta = json.load(f)
    else:
        meta = {}

    # Recover x_min / y_min from trajectory (same logic as run_pipeline_v3)
    print("Loading trajectory ...")
    tx, ty = load_trajectory()
    if tx is not None:
        from version3.config import MAX_RANGE
        pad   = MAX_RANGE + 1.0
        x_min = float(tx.min()) - pad
        y_min = float(ty.min()) - pad
    else:
        x_min = 0.0
        y_min = 0.0

    x_max = x_min + nx * RESOLUTION
    y_max = y_min + ny * RESOLUTION

    # World-coordinate arrays for every cell
    col_idx, row_idx = np.meshgrid(np.arange(nx), np.arange(ny))
    wx = x_min + (col_idx + 0.5) * RESOLUTION
    wy = y_min + (row_idx + 0.5) * RESOLUTION

    # Masks
    occ_mask = grid > 0
    free_mask = grid < 0

    # Occupied cell world coords + log-odds values
    ox = wx[occ_mask]
    oy = wy[occ_mask]
    ov = grid[occ_mask]          # log-odds confidence

    print(f"Occupied cells : {occ_mask.sum():,}")
    print(f"Free cells     : {free_mask.sum():,}")
    print(f"Unknown cells  : {(~occ_mask & ~free_mask).sum():,}")

    # -------------------------------------------------------------------------
    # Figure
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor(DARK_BG)
    gs  = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.3,
                           left=0.07, right=0.96, top=0.92, bottom=0.06)

    # ---- Panel 1: occupied-only top-down (plasma, log-odds confidence) ------
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1, "Top-Down Floor Plan  (occupied cells only)")
    sc1 = ax1.scatter(ox, oy, c=ov, cmap="plasma",
                      s=1.5, alpha=0.9, linewidths=0,
                      norm=Normalize(vmin=0.0, vmax=3.5))
    _colorbar(sc1, ax1, "Log-odds confidence")
    ax1.set_xlabel("X (m)", **LABEL_KW)
    ax1.set_ylabel("Y (m)", **LABEL_KW)
    ax1.set_aspect("equal")
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(y_min, y_max)
    ax1.text(0.02, 0.97, f"{occ_mask.sum():,} occupied cells",
             transform=ax1.transAxes, color="#aaaaaa", fontsize=8, va="top")

    # ---- Panel 2: full occupancy map + trajectory ---------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2, "Full Occupancy Map  (free · unknown · occupied)  + trajectory")

    # Build RGB image: unknown=dark, free=teal-ish, occupied=hot white
    img_rgb = np.zeros((ny, nx, 3), dtype=np.float32)
    # unknown → dark panel background
    img_rgb[~occ_mask & ~free_mask] = [0.06, 0.06, 0.10]
    # free → very dark cyan/teal
    img_rgb[free_mask]  = [0.05, 0.18, 0.20]
    # occupied → bright yellow-white (plasma top)
    img_rgb[occ_mask]   = [1.00, 0.92, 0.50]

    ax2.imshow(np.flipud(img_rgb),
               extent=[x_min, x_max, y_min, y_max],
               origin="lower", aspect="equal", interpolation="nearest")

    if tx is not None:
        ax2.plot(tx, ty, color="#00ccff", lw=0.8, alpha=0.7, zorder=5, label="Robot path")
        ax2.plot(tx[0], ty[0], "o", color="#00ff88", ms=5, zorder=6, label="Start")
        ax2.plot(tx[-1], ty[-1], "s", color="#ff4444", ms=5, zorder=6, label="End")
        leg = ax2.legend(loc="lower right", fontsize=8,
                         facecolor=DARK_BG, edgecolor=SPINE_CLR, labelcolor="white")

    patches = [
        mpatches.Patch(color=[1.0, 0.92, 0.5], label="Occupied"),
        mpatches.Patch(color=[0.05, 0.18, 0.20], label="Free"),
        mpatches.Patch(color=[0.06, 0.06, 0.10], label="Unknown"),
    ]
    ax2.legend(handles=patches, loc="upper left", fontsize=8,
               facecolor=DARK_BG, edgecolor=SPINE_CLR, labelcolor="white")
    ax2.set_xlabel("X (m)", **LABEL_KW)
    ax2.set_ylabel("Y (m)", **LABEL_KW)

    # ---- Panel 3: log-odds value distribution of occupied cells -------------
    ax3 = fig.add_subplot(gs[1, 0])
    _style_ax(ax3, "Log-Odds Distribution  (occupied cells)")
    n3, bins3, patches3 = ax3.hist(ov, bins=40, color="#7b68ee",
                                   edgecolor="none", alpha=0.85)
    # colour bars by log-odds value (matches plasma scale in panel 1)
    norm3 = Normalize(vmin=0.0, vmax=3.5)
    cmap3 = plt.get_cmap("plasma")
    for patch, left in zip(patches3, bins3[:-1]):
        patch.set_facecolor(cmap3(norm3(left + 0.5 * (bins3[1] - bins3[0]))))
    ax3.axvline(ov.mean(), color="#ff6b6b", lw=1.5, ls="--",
                label=f"mean {ov.mean():.2f}")
    ax3.set_xlabel("Log-odds value", **LABEL_KW)
    ax3.set_ylabel("Cell count", **LABEL_KW)
    ax3.legend(facecolor=DARK_BG, edgecolor=SPINE_CLR,
               labelcolor="white", fontsize=9)

    # ---- Panel 4: area breakdown bar chart ----------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    _style_ax(ax4, "Map Coverage Breakdown")
    total       = grid.size
    n_occ       = int(occ_mask.sum())
    n_free      = int(free_mask.sum())
    n_unk       = total - n_occ - n_free
    labels      = ["Occupied", "Free", "Unknown"]
    counts      = [n_occ, n_free, n_unk]
    colors_bar  = ["#ffea70", "#20b2aa", "#2a2a4a"]
    bars        = ax4.barh(labels, counts, color=colors_bar, alpha=0.9, edgecolor="none")
    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / total
        ax4.text(bar.get_width() + total * 0.005, bar.get_y() + bar.get_height() / 2,
                 f"{cnt:,}  ({pct:.1f}%)",
                 va="center", color=TICK_CLR, fontsize=9)
    ax4.set_xlabel("Cell count", **LABEL_KW)
    ax4.set_xlim(0, total * 1.28)
    ax4.invert_yaxis()

    # ---- Super-title + footer -----------------------------------------------
    plt.suptitle(
        "Version-3 — 2D Occupancy Map  (RANSAC ground removal + scan matching)  "
        "— octovis style",
        color="white", fontsize=14, fontweight="bold", y=0.97
    )
    timing_str = (
        f"resolution: {RESOLUTION} m  |  grid: {nx}×{ny} cells  "
        f"({nx*RESOLUTION:.0f}×{ny*RESOLUTION:.0f} m)  |  "
        f"grid RAM: {grid.nbytes/1e6:.1f} MB  |  "
        f"scan matching: coarse+fine grid search"
    )
    if meta:
        timing_str += (
            f"  |  avg {meta.get('timing_per_scan_ms_avg', '?')} ms/scan  "
            f"|  peak RAM: {meta.get('peak_process_ram_mb', '?')} MB"
        )
    fig.text(0.5, 0.015, timing_str, ha="center", color="#888899", fontsize=8.5)

    plt.savefig(str(OUT_PNG), dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"\nSaved: {OUT_PNG}")


if __name__ == "__main__":
    main()
