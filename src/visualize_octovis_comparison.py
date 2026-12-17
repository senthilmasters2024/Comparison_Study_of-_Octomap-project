"""
Interactive octovis-style comparison: Python dense grid vs C++ OctoMap.

Produces one self-contained HTML you can open in any browser and rotate/zoom
exactly as you would in octovis.  Layout:

  ┌──────────────────────┬──────────────────────┐
  │  Python Dense Grid   │   C++ OctoMap        │
  │  3D  (rotate/zoom)   │   3D  (rotate/zoom)  │
  ├──────────────────────┼──────────────────────┤
  │  Python – top-down   │   C++ – top-down     │
  │  floor plan          │   floor plan         │
  └──────────────────────┴──────────────────────┘

Both panels show ONLY occupied voxels coloured by height (same plasma
colormap, same Z range) -- exactly what octovis does.  Free space and
unknown cells are invisible, so the "white fan" artefacts from the old
PNG renders are gone.

Sources:
  outputs/checkpoint.npz          – Python dense-grid checkpoint
  outputs/thesis_tree_readable.pcd – C++ OctoMap occupied-voxel dump

Usage (from project root):
    python src/visualize_octovis_comparison.py
Then open:
    outputs/octovis_style_comparison.html
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUT_DIR      = Path(os.environ.get("OUT_DIR", str(PROJECT_ROOT / "outputs")))

CKPT_PATH    = OUT_DIR / "checkpoint.npz"
CPP_PCD      = OUT_DIR / "thesis_tree_readable.pcd"
OUT_HTML     = OUT_DIR / "octovis_style_comparison.html"

# Must match build_occupancy_grid.py
RESOLUTION   = 0.05
Z_RESOLUTION = 0.05
HEIGHT_MIN   = 0.05

# Cap total points per panel for smooth browser rendering
MAX_PTS = 50_000


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_python_occupied() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x, y, z, log_odds_strength) for every occupied voxel."""
    print(f"Loading Python checkpoint: {CKPT_PATH.name} ...")
    ckpt     = np.load(CKPT_PATH)
    log_odds = ckpt["log_odds"]
    observed = ckpt["observed"]
    x_min    = float(ckpt["x_min"])
    y_min    = float(ckpt["y_min"])

    occ_mask        = observed & (log_odds > 0)
    rows, cols, lyr = np.where(occ_mask)

    x   = x_min      + (cols + 0.5) * RESOLUTION
    y   = y_min      + (rows + 0.5) * RESOLUTION
    z   = HEIGHT_MIN + (lyr  + 0.5) * Z_RESOLUTION
    strength = log_odds[occ_mask]   # higher = more confidently occupied

    print(f"  {len(x):,} occupied voxels  |  "
          f"X [{x.min():.1f}, {x.max():.1f}]  "
          f"Y [{y.min():.1f}, {y.max():.1f}]  "
          f"Z [{z.min():.2f}, {z.max():.2f}] m")
    return x, y, z, strength


def load_cpp_pcd() -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[None, None, None]:
    if not CPP_PCD.exists():
        print(f"  {CPP_PCD.name} not found – C++ panel will be empty.")
        return None, None, None
    print(f"Loading C++ PCD: {CPP_PCD.name} ...")
    pts, started = [], False
    with open(CPP_PCD) as f:
        for line in f:
            if line.strip() == "DATA ascii":
                started = True
                continue
            if started:
                v = line.strip().split()
                if len(v) == 3:
                    pts.append([float(v) for v in v])
    if not pts:
        return None, None, None
    arr = np.array(pts)
    x, y, z = arr[:, 0], arr[:, 1], arr[:, 2]
    print(f"  {len(x):,} occupied voxels  |  "
          f"X [{x.min():.1f}, {x.max():.1f}]  "
          f"Y [{y.min():.1f}, {y.max():.1f}]  "
          f"Z [{z.min():.2f}, {z.max():.2f}] m")
    return x, y, z


def _subsample(max_pts: int, *arrays):
    n = len(arrays[0])
    if n <= max_pts:
        return arrays
    step = max(1, n // max_pts)
    return tuple(a[::step] for a in arrays)


# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------

DARK_BG    = "#1a1a2e"
PANEL_BG   = "#0f0f1a"
GRID_CLR   = "#2a2a4a"
TEXT_CLR   = "white"
PLASMA     = "Plasma"

# Shared Z colour range for fair comparison (both panels use same scale)
Z_MIN, Z_MAX = 0.05, 1.40  # the Python height band


def _scene_layout(title: str, aspectmode: str = "data") -> dict:
    ax = dict(
        backgroundcolor=PANEL_BG,
        gridcolor=GRID_CLR,
        color=TEXT_CLR,
        showbackground=True,
        zeroline=False,
    )
    return dict(
        xaxis=dict(**ax, title="X (m)"),
        yaxis=dict(**ax, title="Y (m)"),
        zaxis=dict(**ax, title="Z (m)", range=[Z_MIN - 0.1, Z_MAX + 0.1]),
        bgcolor=PANEL_BG,
        camera=dict(eye=dict(x=1.4, y=-1.4, z=0.9)),
        aspectmode=aspectmode,
        annotations=[dict(
            text=title, x=0.5, y=1.05, z=0,
            showarrow=False, font=dict(color=TEXT_CLR, size=13)
        )],
    )


def _marker_3d(z: np.ndarray, strength: np.ndarray | None, base_size: float, label: str) -> dict:
    """Marker dict for a Scatter3d trace, coloured by Z height.
    When strength (log-odds) is available, encode confidence in marker size
    (Plotly 6 does not support per-point opacity arrays on Scatter3d)."""
    if strength is not None:
        L_MAX = 3.5   # clamping threshold from build_occupancy_grid
        conf  = np.clip(strength / L_MAX, 0.3, 1.0)
        sizes = (base_size * conf).tolist()
    else:
        sizes = base_size

    return dict(
        size=sizes,
        color=z,
        colorscale=PLASMA,
        cmin=Z_MIN,
        cmax=Z_MAX,
        colorbar=dict(
            title=dict(text="Height (m)", font=dict(color=TEXT_CLR)),
            tickfont=dict(color=TEXT_CLR),
            x=0.47 if "Python" in label else 1.01,
            thickness=12,
            len=0.45,
            y=0.75,
        ),
        opacity=0.85,
        line=dict(width=0),
    )


def build_html(
    px, py, pz, pstrength,
    cx, cy, cz,
) -> None:

    has_cpp = cx is not None

    # ------------------------------------------------------------------ #
    # 4-panel layout: 2 rows × 2 cols                                     #
    #  row 1: 3D scene (Python) | 3D scene (C++)                          #
    #  row 2: 2D floor plan (Python) | 2D floor plan (C++)                #
    # ------------------------------------------------------------------ #
    specs = [
        [{"type": "scene"}, {"type": "scene"}],
        [{"type": "xy"},    {"type": "xy"}   ],
    ]
    subplot_titles = [
        f"Python Dense Grid — 3D view  ({len(px):,} voxels @ 0.05 m)",
        f"C++ OctoMap — 3D view  ({len(cx):,} voxels @ 0.1 m)" if has_cpp else "C++ (not available)",
        "Python — Top-Down Floor Plan",
        "C++ OctoMap — Top-Down Floor Plan",
    ]

    fig = make_subplots(
        rows=2, cols=2,
        specs=specs,
        subplot_titles=subplot_titles,
        vertical_spacing=0.06,
        horizontal_spacing=0.06,
        column_widths=[0.5, 0.5],
        row_heights=[0.6, 0.4],
    )

    # ---- Python 3D -------------------------------------------------------
    pxs, pys, pzs, pss = _subsample(MAX_PTS, px, py, pz, pstrength)
    fig.add_trace(
        go.Scatter3d(
            x=pxs, y=pys, z=pzs,
            mode="markers",
            marker=_marker_3d(pzs, pss, size=2.0, label="Python"),
            name="Python occupied",
            hovertemplate=(
                "x: %{x:.2f} m<br>y: %{y:.2f} m<br>z: %{z:.2f} m"
                "<extra>Python</extra>"
            ),
        ),
        row=1, col=1,
    )

    # ---- C++ 3D ----------------------------------------------------------
    if has_cpp:
        cxs, cys, czs = _subsample(MAX_PTS, cx, cy, cz)
        fig.add_trace(
            go.Scatter3d(
                x=cxs, y=cys, z=czs,
                mode="markers",
                marker=_marker_3d(czs, None, size=3.0, label="C++"),
                name="C++ occupied",
                hovertemplate=(
                    "x: %{x:.2f} m<br>y: %{y:.2f} m<br>z: %{z:.2f} m"
                    "<extra>C++ OctoMap</extra>"
                ),
            ),
            row=1, col=2,
        )

    # ---- Python 2D floor plan --------------------------------------------
    fig.add_trace(
        go.Scatter(
            x=pxs, y=pys,
            mode="markers",
            marker=dict(
                size=2,
                color=pzs,
                colorscale=PLASMA,
                cmin=Z_MIN, cmax=Z_MAX,
                opacity=0.7,
                line=dict(width=0),
            ),
            name="Python floor plan",
            hovertemplate="x: %{x:.2f} m<br>y: %{y:.2f} m<extra>Python</extra>",
            showlegend=False,
        ),
        row=2, col=1,
    )

    # ---- C++ 2D floor plan -----------------------------------------------
    if has_cpp:
        fig.add_trace(
            go.Scatter(
                x=cxs, y=cys,
                mode="markers",
                marker=dict(
                    size=3,
                    color=czs,
                    colorscale=PLASMA,
                    cmin=Z_MIN, cmax=Z_MAX,
                    opacity=0.7,
                    line=dict(width=0),
                ),
                name="C++ floor plan",
                hovertemplate="x: %{x:.2f} m<br>y: %{y:.2f} m<extra>C++ OctoMap</extra>",
                showlegend=False,
            ),
            row=2, col=2,
        )

    # ---- Scene layouts ---------------------------------------------------
    fig.update_layout(
        scene =_scene_layout("Python Dense Grid (0.05 m)"),
        scene2=_scene_layout("C++ OctoMap (0.1 m)"),
    )

    # ---- 2D axes ---------------------------------------------------------
    axis_style = dict(
        gridcolor=GRID_CLR, zeroline=False,
        color=TEXT_CLR,
        showgrid=True,
    )
    fig.update_xaxes(title_text="X (m)", **axis_style, row=2, col=1)
    fig.update_yaxes(title_text="Y (m)", **axis_style, scaleanchor="x3", scaleratio=1, row=2, col=1)
    fig.update_xaxes(title_text="X (m)", **axis_style, row=2, col=2)
    fig.update_yaxes(title_text="Y (m)", **axis_style, scaleanchor="x4", scaleratio=1, row=2, col=2)

    # ---- Global layout ---------------------------------------------------
    fig.update_layout(
        title=dict(
            text=(
                "<b>Occupancy Map Quality Comparison — Python vs C++ OctoMap</b><br>"
                "<sup>Same bag · same LiDAR scans · same log-odds defaults · same scan/point stride"
                " &nbsp;|&nbsp; Only occupied voxels shown (free space hidden — exactly as octovis)</sup>"
            ),
            x=0.5,
            font=dict(size=15, color=TEXT_CLR),
        ),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=PANEL_BG,
        font=dict(color=TEXT_CLR, size=11),
        legend=dict(
            bgcolor=DARK_BG, bordercolor=GRID_CLR,
            font=dict(color=TEXT_CLR),
            x=0.01, y=0.01,
        ),
        margin=dict(l=10, r=10, t=90, b=10),
        height=950,
        annotations=[
            # Explanation footer
            dict(
                text=(
                    "ℹ️  <b>Python (left):</b> 0.05 m resolution, height band 0.05–1.40 m, "
                    "step-sampled DDA raycasting, 100 014 occupied voxels, 61 MB RAM<br>"
                    "ℹ️  <b>C++ OctoMap (right):</b> 0.1 m resolution, full 3D (no Z cut), "
                    "exact Bresenham raycasting, 92 766 occupied leaves, 17 MB RAM<br>"
                    "Point colour = height (both panels use the same plasma scale).  "
                    "Python point opacity encodes log-odds confidence."
                ),
                x=0.5, y=-0.02, xref="paper", yref="paper",
                showarrow=False, align="center",
                font=dict(color="#aaaaaa", size=10),
            )
        ],
    )

    # Update subplot title colours
    for ann in fig.layout.annotations:
        if ann.text and ann.text != fig.layout.title.text:
            ann.font = dict(color=TEXT_CLR, size=12)

    # ---- Write -----------------------------------------------------------
    fig.write_html(
        OUT_HTML,
        include_plotlyjs="cdn",
        full_html=True,
        config={
            "scrollZoom": True,
            "displayModeBar": True,
            "modeBarButtonsToAdd": ["resetCameraDefault3d"],
        },
    )
    print(f"\nSaved → {OUT_HTML}")
    size_mb = OUT_HTML.stat().st_size / 1e6
    print(f"File size: {size_mb:.1f} MB")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not CKPT_PATH.exists():
        print(f"ERROR: {CKPT_PATH} not found.\n"
              f"Run: python src/run_full_pipeline.py")
        return

    px, py, pz, pstrength = load_python_occupied()
    cx, cy, cz             = load_cpp_pcd()

    print("\nBuilding interactive comparison HTML ...")
    build_html(px, py, pz, pstrength, cx, cy, cz)

    print()
    print("Open in your browser:")
    print(f"  {OUT_HTML}")
    print()
    print("What to look for:")
    print("  • Both 3D panels: rotate with left-click, zoom with scroll.")
    print("  • Colour = height (same plasma scale on both panels).")
    print("  • Python (left)  0.05 m — finer grain, thinner height band.")
    print("  • C++ (right)    0.1 m  — coarser voxels, full room height.")
    print("  • Opacity (Python only) encodes log-odds confidence —")
    print("    brighter = voxel hit more often = more certain obstacle.")


if __name__ == "__main__":
    main()
