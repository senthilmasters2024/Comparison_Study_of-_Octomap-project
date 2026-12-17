# visualize_3d_interactive.py
# Creates an interactive 3D map you can rotate, zoom, and explore in a browser.
# Opens automatically when done.

import numpy as np
import webbrowser
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PCD_FILE = Path(__file__).resolve().parent.parent / "outputs" / "thesis_tree_occupied.pcd"
OUT_HTML = Path(__file__).resolve().parent.parent / "outputs" / "octomap_3d_interactive.html"

# ---------------------------------------------------------------------------
# Load PCD
# ---------------------------------------------------------------------------
def load_pcd(path):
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
    return np.array(pts)

print(f"Loading point cloud...")
pts = load_pcd(PCD_FILE)
x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
print(f"  {len(pts):,} occupied voxels")
print(f"  Space: {x.max()-x.min():.1f} x {y.max()-y.min():.1f} x {z.max()-z.min():.1f} m")

# Downsample slightly for smooth browser rendering (keep ~40k points)
step = max(1, len(pts) // 40000)
xs, ys, zs = x[::step], y[::step], z[::step]

# Colour by height
colors = zs

# ---------------------------------------------------------------------------
# Build interactive figure
# ---------------------------------------------------------------------------
fig = make_subplots(
    rows=1, cols=2,
    specs=[[{"type": "scatter3d"}, {"type": "scatter"}]],
    column_widths=[0.65, 0.35],
    subplot_titles=["3D Occupancy Map — rotate & zoom freely", "Top-Down Floor Plan"]
)

# 3D scatter
fig.add_trace(
    go.Scatter3d(
        x=xs, y=ys, z=zs,
        mode='markers',
        marker=dict(
            size=1.5,
            color=colors,
            colorscale='Plasma',
            colorbar=dict(title="Height (m)", x=0.62, thickness=12),
            opacity=0.8,
        ),
        name='Occupied voxels',
        hovertemplate="x: %{x:.2f} m<br>y: %{y:.2f} m<br>z: %{z:.2f} m<extra></extra>",
    ),
    row=1, col=1
)

# 2D top-down floor plan
fig.add_trace(
    go.Scatter(
        x=xs, y=ys,
        mode='markers',
        marker=dict(
            size=2,
            color=colors,
            colorscale='Plasma',
            opacity=0.6,
        ),
        name='Floor plan',
        hovertemplate="x: %{x:.2f} m<br>y: %{y:.2f} m<extra></extra>",
    ),
    row=1, col=2
)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
fig.update_layout(
    title=dict(
        text=(f"<b>3D Occupancy Map — Thesis LiDAR Data (C++ OctoMap)</b><br>"
              f"<sup>{len(pts):,} occupied voxels &nbsp;|&nbsp; "
              f"{x.max()-x.min():.1f} × {y.max()-y.min():.1f} × {z.max()-z.min():.1f} m &nbsp;|&nbsp; "
              f"resolution 0.1 m &nbsp;|&nbsp; 1,038 real LiDAR scans</sup>"),
        x=0.5,
        font=dict(size=15, color='white'),
    ),
    paper_bgcolor='#1a1a2e',
    plot_bgcolor='#0f0f1a',
    font=dict(color='white'),
    scene=dict(
        xaxis=dict(title='X (m)', backgroundcolor='#0f0f1a', gridcolor='#333355', color='white'),
        yaxis=dict(title='Y (m)', backgroundcolor='#0f0f1a', gridcolor='#333355', color='white'),
        zaxis=dict(title='Z height (m)', backgroundcolor='#0f0f1a', gridcolor='#333355', color='white'),
        bgcolor='#0f0f1a',
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
        aspectmode='data',
    ),
    scene_dragmode='orbit',
    legend=dict(bgcolor='#1a1a2e', bordercolor='#444466'),
    margin=dict(l=0, r=0, t=80, b=0),
    height=700,
)

fig.update_xaxes(
    title_text='X (m)', gridcolor='#333355', zeroline=False,
    title_font=dict(color='white'), tickfont=dict(color='white'),
    row=1, col=2
)
fig.update_yaxes(
    title_text='Y (m)', gridcolor='#333355', zeroline=False,
    title_font=dict(color='white'), tickfont=dict(color='white'),
    scaleanchor='x', scaleratio=1,
    row=1, col=2
)

# ---------------------------------------------------------------------------
# Save and open
# ---------------------------------------------------------------------------
fig.write_html(
    OUT_HTML,
    include_plotlyjs='cdn',
    full_html=True,
    config={'scrollZoom': True, 'displayModeBar': True}
)
print(f"\nSaved: {OUT_HTML}")
print("Opening in browser...")
webbrowser.open(OUT_HTML.as_uri())
