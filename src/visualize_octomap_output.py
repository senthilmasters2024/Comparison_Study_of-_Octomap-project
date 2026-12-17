# visualize_octomap_output.py
# Reads the C++ octomap output (thesis_tree_occupied.pcd) and produces
# four views of the 3D map: top-down floor plan, 3D scatter, side view, height histogram.

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path

PCD_FILE  = Path(__file__).resolve().parent.parent / "outputs" / "thesis_tree_occupied.pcd"
OUT_FILE  = Path(__file__).resolve().parent.parent / "outputs" / "octomap_cpp_map_views.png"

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

print(f"Loading: {PCD_FILE}")
pts = load_pcd(PCD_FILE)
print(f"Loaded {len(pts):,} occupied voxels")

x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
print(f"X: [{x.min():.2f}, {x.max():.2f}]  "
      f"Y: [{y.min():.2f}, {y.max():.2f}]  "
      f"Z: [{z.min():.2f}, {z.max():.2f}] metres")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor('#1a1a2e')

title_kw  = dict(color='white', fontsize=13, fontweight='bold', pad=10)
label_kw  = dict(color='#aaaaaa', fontsize=10)

# ── 1. Top-down (floor plan) ──────────────────────────────────────────────
ax1 = fig.add_subplot(2, 2, 1)
ax1.set_facecolor('#0f0f1a')
sc1 = ax1.scatter(x, y, c=z, cmap='plasma', s=1.2, alpha=0.7, linewidths=0)
cb1 = plt.colorbar(sc1, ax=ax1, pad=0.02)
cb1.set_label('Height (m)', color='#aaaaaa', fontsize=9)
cb1.ax.yaxis.set_tick_params(color='#aaaaaa')
plt.setp(cb1.ax.yaxis.get_ticklabels(), color='#aaaaaa')
ax1.set_title('Top-Down View (Floor Plan)', **title_kw)
ax1.set_xlabel('X (m)', **label_kw)
ax1.set_ylabel('Y (m)', **label_kw)
ax1.tick_params(colors='#aaaaaa')
ax1.set_aspect('equal')
for spine in ax1.spines.values():
    spine.set_edgecolor('#444466')

# ── 2. 3D scatter ─────────────────────────────────────────────────────────
ax2 = fig.add_subplot(2, 2, 2, projection='3d')
ax2.set_facecolor('#0f0f1a')
# Downsample for 3D to keep it fast
step = max(1, len(pts) // 15000)
sc2  = ax2.scatter(x[::step], y[::step], z[::step],
                   c=z[::step], cmap='plasma', s=1.5, alpha=0.6, linewidths=0)
ax2.set_title('3D Occupancy Map', **title_kw)
ax2.set_xlabel('X (m)', **label_kw)
ax2.set_ylabel('Y (m)', **label_kw)
ax2.set_zlabel('Z (m)', **label_kw)
ax2.tick_params(colors='#aaaaaa')
ax2.xaxis.pane.fill = False
ax2.yaxis.pane.fill = False
ax2.zaxis.pane.fill = False
ax2.xaxis.pane.set_edgecolor('#333355')
ax2.yaxis.pane.set_edgecolor('#333355')
ax2.zaxis.pane.set_edgecolor('#333355')
ax2.view_init(elev=35, azim=-60)

# ── 3. Side view (X–Z)  ───────────────────────────────────────────────────
ax3 = fig.add_subplot(2, 2, 3)
ax3.set_facecolor('#0f0f1a')
sc3 = ax3.scatter(x, z, c=y, cmap='viridis', s=1.2, alpha=0.6, linewidths=0)
cb3 = plt.colorbar(sc3, ax=ax3, pad=0.02)
cb3.set_label('Y depth (m)', color='#aaaaaa', fontsize=9)
cb3.ax.yaxis.set_tick_params(color='#aaaaaa')
plt.setp(cb3.ax.yaxis.get_ticklabels(), color='#aaaaaa')
ax3.set_title('Side View (X–Z, coloured by depth)', **title_kw)
ax3.set_xlabel('X (m)', **label_kw)
ax3.set_ylabel('Z height (m)', **label_kw)
ax3.tick_params(colors='#aaaaaa')
for spine in ax3.spines.values():
    spine.set_edgecolor('#444466')

# ── 4. Height histogram ───────────────────────────────────────────────────
ax4 = fig.add_subplot(2, 2, 4)
ax4.set_facecolor('#0f0f1a')
ax4.hist(z, bins=60, color='#7b68ee', edgecolor='none', alpha=0.85)
ax4.axvline(z.mean(), color='#ff6b6b', linewidth=1.5, linestyle='--', label=f'mean {z.mean():.2f} m')
ax4.set_title('Voxel Height Distribution', **title_kw)
ax4.set_xlabel('Z height (m)', **label_kw)
ax4.set_ylabel('Voxel count', **label_kw)
ax4.tick_params(colors='#aaaaaa')
ax4.legend(facecolor='#1a1a2e', edgecolor='#444466', labelcolor='white', fontsize=9)
for spine in ax4.spines.values():
    spine.set_edgecolor('#444466')

# ── Stats annotation ──────────────────────────────────────────────────────
stats = (f"C++ OctoMap output  |  resolution: 0.1 m  |  "
         f"{len(pts):,} occupied voxels  |  "
         f"{x.max()-x.min():.1f} × {y.max()-y.min():.1f} × {z.max()-z.min():.1f} m³")
fig.text(0.5, 0.01, stats, ha='center', color='#888899', fontsize=9)

plt.suptitle('3D Occupancy Map — Thesis LiDAR Data (C++ OctoMap)',
             color='white', fontsize=15, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.96])
plt.savefig(OUT_FILE, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"\nSaved: {OUT_FILE}")
