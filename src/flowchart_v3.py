"""
Generates a flowchart for the Version-3 pipeline
(RANSAC ground removal + scan matching + 2D occupancy grid).

Output: outputs/v3_flowchart.png

Usage:
    python src/flowchart_v3.py
"""
from __future__ import annotations
from pathlib import Path
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(os.environ.get("OUT_DIR",
               str(Path(__file__).resolve().parent.parent / "outputs")))
OUT_PNG = OUT_DIR / "v3_flowchart.png"

# ── colour palette ────────────────────────────────────────────────────────────
DARK_BG    = "#1a1a2e"
BOX_IO     = "#16213e"       # input / output boxes
BOX_PROC   = "#0f3460"       # process steps
BOX_RANSAC = "#533483"       # RANSAC (highlight)
BOX_MATCH  = "#e94560"       # scan matching (highlight)
BOX_CAST   = "#1a6b5a"       # ray casting
BOX_LOOP   = "#1e3a5f"       # loop header / footer
BOX_DIAM   = "#2d4263"       # decision diamond
TEXT_MAIN  = "white"
TEXT_DIM   = "#aaaacc"
ARROW_CLR  = "#7799cc"
LOOP_EDGE  = "#4488aa"

FIG_W, FIG_H = 14, 22


# ── drawing helpers ───────────────────────────────────────────────────────────

def rect(ax, cx, cy, w, h, color, text, fontsize=9.5,
         text2=None, text2_color="#aaaacc", radius=0.25, bold=False):
    """Rounded rectangle with optional two-line label."""
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                         boxstyle=f"round,pad=0,rounding_size={radius}",
                         linewidth=1.2, edgecolor="#5588aa",
                         facecolor=color, zorder=3)
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    if text2:
        ax.text(cx, cy + h * 0.13, text, ha="center", va="center",
                color=TEXT_MAIN, fontsize=fontsize, fontweight=weight, zorder=4)
        ax.text(cx, cy - h * 0.22, text2, ha="center", va="center",
                color=text2_color, fontsize=fontsize - 1.5, zorder=4)
    else:
        ax.text(cx, cy, text, ha="center", va="center",
                color=TEXT_MAIN, fontsize=fontsize, fontweight=weight, zorder=4)


def diamond(ax, cx, cy, w, h, color, text, fontsize=9):
    """Decision diamond."""
    dx, dy = w / 2, h / 2
    coords = [(cx, cy + dy), (cx + dx, cy),
              (cx, cy - dy), (cx - dx, cy), (cx, cy + dy)]
    xs, ys = zip(*coords)
    ax.fill(xs, ys, color=color, zorder=3)
    ax.plot(xs, ys, color="#5588aa", lw=1.2, zorder=4)
    ax.text(cx, cy, text, ha="center", va="center",
            color=TEXT_MAIN, fontsize=fontsize, zorder=5)


def arrow(ax, x1, y1, x2, y2, label="", color=ARROW_CLR, lw=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=14),
                zorder=2)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + 0.15, my, label, color=TEXT_DIM, fontsize=8, va="center")


def dashed_rect(ax, cx, cy, w, h, color=LOOP_EDGE, label=""):
    """Dashed border rectangle for grouping."""
    r = mpatches.FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                 boxstyle="round,pad=0,rounding_size=0.3",
                                 linewidth=1.5, linestyle="--",
                                 edgecolor=color, facecolor="none", zorder=1)
    ax.add_patch(r)
    if label:
        ax.text(cx - w / 2 + 0.15, cy + h / 2 - 0.12, label,
                color=color, fontsize=8.5, va="top", style="italic")


def main():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")

    CX = 7.0        # centre X for main column
    W  = 6.0        # standard box width
    H  = 0.72       # standard box height
    GAP = 1.05      # vertical gap between box centres

    # ── Y positions (top → bottom) ───────────────────────────────────────────
    y = {
        "title"   : 21.3,
        "input"   : 20.3,
        "traj"    : 19.2,
        "grid"    : 18.15,
        "init"    : 17.1,
        "loop_top": 16.4,   # dashed group top
        "decode"  : 15.9,
        "selfhit" : 14.85,
        "subsamp" : 13.8,
        "transform": 12.75,
        "rangeclip": 11.7,
        "coarsez"  : 10.65,
        "ransac"   : 9.6,
        "project"  : 8.55,
        "diam"     : 7.55,
        "match"    : 6.5,
        "apply"    : 5.6,
        "cast"     : 4.55,
        "update"   : 3.5,
        "loop_bot" : 2.85,  # loop-back arrow level
        "more_scans": 2.55,
        "output"   : 1.55,
        "files"    : 0.6,
    }

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.text(CX, y["title"], "Version-3 Pipeline — 2D Occupancy Grid",
            ha="center", va="center", color="white",
            fontsize=16, fontweight="bold")
    ax.text(CX, y["title"] - 0.45,
            "RANSAC Ground Removal  ·  Scan Matching  ·  2D DDA Ray Casting",
            ha="center", va="center", color=TEXT_DIM, fontsize=10)

    # ── INPUT ─────────────────────────────────────────────────────────────────
    rect(ax, CX, y["input"], W, H, BOX_IO,
         "ROS2 Bag File  (.db3 + metadata.yaml)",
         text2="/rslidar_points   /tf   /tf_static",
         bold=True, fontsize=10)

    arrow(ax, CX, y["input"] - H/2, CX, y["traj"] + H/2)

    # ── Step 1: Trajectory ────────────────────────────────────────────────────
    rect(ax, CX, y["traj"], W, H, BOX_PROC,
         "① Load Trajectory  from /tf",
         text2="odom → base_footprint  |  6,231 poses  |  nearest-neighbour lookup")

    arrow(ax, CX, y["traj"] - H/2, CX, y["grid"] + H/2)

    # ── Step 2: Grid dims ─────────────────────────────────────────────────────
    rect(ax, CX, y["grid"], W, H, BOX_PROC,
         "② Compute 2D Grid Dimensions",
         text2="x_min/y_min = trajectory bbox − padding (MAX_RANGE + 1 m)")

    arrow(ax, CX, y["grid"] - H/2, CX, y["init"] + H/2)

    # ── Step 3: Init mapper ───────────────────────────────────────────────────
    rect(ax, CX, y["init"], W, H, BOX_PROC,
         "③ Initialise OccupancyMapper2D",
         text2="float32 grid  628 × 721 cells  (31 × 36 m)  |  1.8 MB RAM")

    arrow(ax, CX, y["init"] - H/2, CX, y["loop_top"] - 0.05)

    # ── SCAN LOOP dashed group ────────────────────────────────────────────────
    loop_h = y["loop_top"] - y["loop_bot"] + 0.1
    dashed_rect(ax, CX, (y["loop_top"] + y["loop_bot"]) / 2,
                W + 2.2, loop_h, color=LOOP_EDGE,
                label="  For each LiDAR scan  (stride = 2)")

    # ── Decode ────────────────────────────────────────────────────────────────
    rect(ax, CX, y["decode"], W, H, BOX_PROC,
         "④ Decode PointCloud2",
         text2="PointCloud2 → Nx3 float32  |  remove NaN")

    arrow(ax, CX, y["decode"] - H/2, CX, y["selfhit"] + H/2)

    # ── Self-hit filter ───────────────────────────────────────────────────────
    rect(ax, CX, y["selfhit"], W, H, BOX_PROC,
         "⑤ Self-Hit Removal  (sensor frame)",
         text2="bearing 30–140°, range < 1.4 m  →  drop robot-body returns")

    arrow(ax, CX, y["selfhit"] - H/2, CX, y["subsamp"] + H/2)

    # ── Subsampling ───────────────────────────────────────────────────────────
    rect(ax, CX, y["subsamp"], W, H, BOX_PROC,
         "⑥ Point Subsampling",
         text2="keep every 3rd point  →  reduces compute load")

    arrow(ax, CX, y["subsamp"] - H/2, CX, y["transform"] + H/2)

    # ── Transform ────────────────────────────────────────────────────────────
    rect(ax, CX, y["transform"], W, H, BOX_PROC,
         "⑦ Transform to Odom Frame",
         text2="pts_odom = pts_rslidar @ R_bf.T  +  origin_odom")

    arrow(ax, CX, y["transform"] - H/2, CX, y["rangeclip"] + H/2)

    # ── Range clip ────────────────────────────────────────────────────────────
    rect(ax, CX, y["rangeclip"], W, H, BOX_PROC,
         "⑧ Range Clipping",
         text2="drop points beyond MAX_RANGE = 12 m")

    arrow(ax, CX, y["rangeclip"] - H/2, CX, y["coarsez"] + H/2)

    # ── Coarse Z ─────────────────────────────────────────────────────────────
    rect(ax, CX, y["coarsez"], W, H, BOX_PROC,
         "⑨ Coarse Z Pre-Filter",
         text2="keep  −0.10 m < z < 1.60 m  (fast band before RANSAC)")

    arrow(ax, CX, y["coarsez"] - H/2, CX, y["ransac"] + H/2)

    # ── RANSAC ────────────────────────────────────────────────────────────────
    rect(ax, CX, y["ransac"], W, H + 0.15, BOX_RANSAC,
         "⑩ RANSAC Ground Plane Removal",
         text2="sample lowest 30 %  →  50 iterations  →  keep  8–125 cm above plane",
         bold=True, fontsize=10)

    arrow(ax, CX, y["ransac"] - (H+0.15)/2, CX, y["project"] + H/2)

    # ── Project 3D→2D ────────────────────────────────────────────────────────
    rect(ax, CX, y["project"], W, H, BOX_PROC,
         "(11) Project  3D -> 2D",
         text2="keep only (x, y)  —  Z dimension discarded")

    arrow(ax, CX, y["project"] - H/2, CX, y["diam"] + 0.38)

    # ── Decision diamond ──────────────────────────────────────────────────────
    diamond(ax, CX, y["diam"], 4.2, 0.78, BOX_DIAM,
            "scan_index  >=  MATCH_START (20)?")

    # NO branch → right bypass to ray casting
    NO_X = CX + 3.5
    arrow(ax, CX + 2.1, y["diam"], NO_X, y["diam"],
          label="  No", color="#aaaacc")
    ax.annotate("", xy=(NO_X, y["cast"] + H/2),
                xytext=(NO_X, y["diam"]),
                arrowprops=dict(arrowstyle="-|>", color="#aaaacc", lw=1.2,
                                mutation_scale=12), zorder=2)
    ax.annotate("", xy=(CX + W/2, y["cast"] + H/2),
                xytext=(NO_X, y["cast"] + H/2),
                arrowprops=dict(arrowstyle="-|>", color="#aaaacc", lw=1.2,
                                mutation_scale=12), zorder=2)

    # YES branch → match box
    arrow(ax, CX, y["diam"] - 0.38, CX, y["match"] + H/2 + 0.15,
          label="  Yes", color=BOX_MATCH)

    # ── Scan matching ─────────────────────────────────────────────────────────
    rect(ax, CX, y["match"], W, H + 0.15, BOX_MATCH,
         "(12) Scan Matching  (coarse -> fine grid search)",
         text2="coarse: +/-0.45 m, +/-0.15 rad  ->  fine: +/-0.15 m, +/-0.06 rad  ->  best (dx, dy, dtheta)",
         bold=True, fontsize=10)

    arrow(ax, CX, y["match"] - (H+0.15)/2, CX, y["apply"] + H/2)

    # ── Apply correction ──────────────────────────────────────────────────────
    rect(ax, CX, y["apply"], W, H, BOX_PROC,
         "(13) Apply Pose Correction",
         text2="origin += (dx, dy)  |  rotate pts2d by dtheta around corrected origin")

    arrow(ax, CX, y["apply"] - H/2, CX, y["cast"] + H/2)

    # ── Ray casting ───────────────────────────────────────────────────────────
    rect(ax, CX, y["cast"], W, H + 0.1, BOX_CAST,
         "(14) 2D DDA Ray Casting",
         text2="free cells along each ray (L_FREE)  |  occupied at endpoint (L_OCC)",
         bold=True, fontsize=10)

    arrow(ax, CX, y["cast"] - (H+0.1)/2, CX, y["update"] + H/2)

    # ── Log-odds update ───────────────────────────────────────────────────────
    rect(ax, CX, y["update"], W, H, BOX_PROC,
         "(15) Log-Odds Update + Clamp",
         text2="np.add.at(delta, ...)  |  clip grid to [L_MIN, L_MAX]  =  [-2.0, +3.5]")

    # Loop-back arrow (right side)
    BACK_X = CX + W/2 + 0.9
    bot_y  = y["update"] - H/2 - 0.1
    top_y  = y["decode"] + H/2 + 0.1
    ax.plot([CX + W/2, BACK_X, BACK_X, CX + W/2],
            [y["update"] - H/2, y["update"] - H/2,
             y["decode"] + H/2, y["decode"] + H/2],
            color=LOOP_EDGE, lw=1.8, linestyle="--", zorder=2)
    ax.annotate("", xy=(CX + W/2, y["decode"] + H/2),
                xytext=(BACK_X, y["decode"] + H/2),
                arrowprops=dict(arrowstyle="-|>", color=LOOP_EDGE,
                                lw=1.5, mutation_scale=13), zorder=2)
    ax.text(BACK_X + 0.1, (top_y + bot_y) / 2,
            "next scan", color=LOOP_EDGE, fontsize=8.5,
            rotation=90, va="center", ha="left")

    # ── After loop: outputs ───────────────────────────────────────────────────
    arrow(ax, CX, y["update"] - H/2, CX, y["output"] + H/2 + 0.05,
          color="#aaaacc")

    rect(ax, CX, y["output"], W, H, BOX_IO,
         "All Scans Processed  →  Save Outputs",
         bold=True, fontsize=10)

    # Three output file boxes
    FW, FH = 1.7, 0.55
    fxs = [CX - 2.1, CX, CX + 2.1]
    flabels = ["v3_map.png\n(greyscale map)",
               "v3_map.npy\n(log-odds grid)",
               "v3_timing.json\n(benchmark)"]
    fcolors = [BOX_RANSAC, BOX_CAST, BOX_DIAM]
    for fx, fl, fc in zip(fxs, flabels, fcolors):
        arrow(ax, fx, y["output"] - H/2, fx, y["files"] + FH/2 + 0.05,
              color="#aaaacc")
        rect(ax, fx, y["files"], FW, FH, fc, fl, fontsize=8)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_items = [
        (BOX_IO,     "Input / Output"),
        (BOX_PROC,   "Processing step"),
        (BOX_RANSAC, "RANSAC ground removal  (key innovation)"),
        (BOX_MATCH,  "Scan matching  (key innovation)"),
        (BOX_CAST,   "2D ray casting"),
        (BOX_DIAM,   "Decision / branch"),
    ]
    lx, ly = 0.55, 4.2
    for i, (clr, lbl) in enumerate(legend_items):
        patch = FancyBboxPatch((lx, ly - i * 0.52), 0.55, 0.35,
                               boxstyle="round,pad=0,rounding_size=0.06",
                               facecolor=clr, edgecolor="#5588aa", lw=1, zorder=5)
        ax.add_patch(patch)
        ax.text(lx + 0.7, ly - i * 0.52 + 0.175, lbl,
                va="center", color=TEXT_DIM, fontsize=8.5, zorder=6)

    ax.text(lx + 0.275, ly + 0.6, "Legend", ha="center",
            color="white", fontsize=9, fontweight="bold")

    plt.tight_layout(pad=0)
    plt.savefig(str(OUT_PNG), dpi=150, bbox_inches="tight",
                facecolor=DARK_BG)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
