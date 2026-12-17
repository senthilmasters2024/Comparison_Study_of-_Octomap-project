"""
Visualise the occupancy grid(s) produced by build_occupancy_grid.py /
sparse_occupancy_grid.py / compare_octomap.py.

This script did not exist in the original run -- the PNGs in outputs/ were
produced ad-hoc while exploring the data. It is added here so the "Python
script -> 2D occupancy grid image" deliverable (expose section 6, Primary
Output) is fully reproducible from the checked-in text/binary artefacts,
without re-reading the (multi-GB) rosbag.

Three renders, matching the images already in outputs/:
  1. occupancy_grid.png          - collapsed top-down view of the dense grid
  2. occupancy_grid_cropped.png  - same, auto-cropped to the observed bbox
  3. comparison_side_by_side.png - dense grid vs. real OctoMap, side by side
                                    (only if octomap_checkpoint.bt + the
                                    octomap-python package are available)

Usage (from the project root, with the venv active):
  python src/visualize.py                     # grid + cropped grid
  python src/visualize.py --compare           # also render the OctoMap comparison
  python src/visualize.py --grid-txt PATH --out-dir PATH
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless-safe: never requires a display to save a PNG
import matplotlib.pyplot as plt

# 0=free, 1=occupied, 2=unknown (must match build_occupancy_grid.write_text_grid)
FREE, OCCUPIED, UNKNOWN = 0, 1, 2

# black=occupied, white=free, grey=unknown -- same convention as the
# original debug plots.
CMAP = matplotlib.colors.ListedColormap(["white", "black", "0.5"])


def read_text_grid(path: Path) -> tuple[np.ndarray, dict]:
    """Parse the SHAPE/RESOLUTION/LAYER text format written by
    build_occupancy_grid.write_text_grid(). Returns (state[rows,cols,layers], meta)."""
    with open(path) as f:
        header = {}
        line = f.readline()
        n_rows, n_cols, n_layers = map(int, line.split()[1:])
        header["shape"] = (n_rows, n_cols, n_layers)

        line = f.readline()
        if line.startswith("RESOLUTION_XY"):
            header["resolution_xy"] = float(line.split()[1])
            line = f.readline()
        if line.startswith("RESOLUTION_Z"):
            header["resolution_z"] = float(line.split()[1])
            line = f.readline()
        if line.startswith("HEIGHT_BAND"):
            parts = line.split()
            header["height_band"] = (float(parts[1]), float(parts[2]))
            line = f.readline()
        # remaining header line is "VALUES 0=free 1=occupied 2=unknown"

        state = np.empty((n_rows, n_cols, n_layers), dtype=np.uint8)
        layer = -1
        row_i = 0
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("LAYER"):
                layer = int(line.split()[1])
                row_i = 0
                continue
            if not line:
                continue
            state[row_i, :, layer] = np.frombuffer(line.encode("ascii"), dtype=np.uint8) - ord("0")
            row_i += 1
    return state, header


def collapse_top_down(state: np.ndarray) -> np.ndarray:
    """Collapse the (rows, cols, layers) grid across Z into one (rows, cols)
    image: a cell is Occupied if ANY layer at that (row, col) is occupied,
    else Free if any layer is free, else Unknown. This is a display
    convenience only (see expose note: the underlying map stays full 3D)."""
    occ_any = (state == OCCUPIED).any(axis=2)
    free_any = (state == FREE).any(axis=2)
    out = np.full(state.shape[:2], UNKNOWN, dtype=np.uint8)
    out[free_any] = FREE
    out[occ_any] = OCCUPIED  # occupied wins over free where both appear
    return out


def crop_to_observed(img: np.ndarray) -> np.ndarray:
    """Trim rows/cols that are entirely Unknown (the padding/margin around
    the trajectory that no ray ever reached), matching occupancy_grid_cropped.png."""
    observed_rows = np.where((img != UNKNOWN).any(axis=1))[0]
    observed_cols = np.where((img != UNKNOWN).any(axis=0))[0]
    if len(observed_rows) == 0 or len(observed_cols) == 0:
        return img
    r0, r1 = observed_rows[0], observed_rows[-1] + 1
    c0, c1 = observed_cols[0], observed_cols[-1] + 1
    return img[r0:r1, c0:c1]


def save_grid_png(img: np.ndarray, out_path: Path, title: str, resolution: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(img, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_axis_off()
    subtitle = f"({resolution:.2f}m/cell)" if resolution else ""
    ax.set_title(f"{title} {subtitle}\nblack=occupied  white=free  grey=unknown")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def octomap_top_down(bt_path: Path, height_band: tuple[float, float]) -> np.ndarray | None:
    """Load a real OctoMap .bt tree and collapse it to the same style of
    top-down grid, for a like-for-like visual comparison. Returns None if
    the octomap-python bindings are not installed (comparison is then
    skipped, the rest of the script still works)."""
    try:
        import octomap
    except ImportError:
        print("octomap-python not installed -- skipping the OctoMap comparison render "
              "(pip install octomap-python to enable it).")
        return None

    tree = octomap.OcTree(0.05)
    tree.readBinary(str(bt_path).encode())

    xs, ys, occ = [], [], []
    for leaf in tree.begin_leafs():
        coord = leaf.getCoordinate()
        z = coord[2]
        if not (height_band[0] <= z <= height_band[1]):
            continue
        xs.append(coord[0])
        ys.append(coord[1])
        occ.append(tree.isNodeOccupied(leaf))

    if not xs:
        return None
    xs, ys, occ = np.array(xs), np.array(ys), np.array(occ)
    res = tree.getResolution()
    col = np.round((xs - xs.min()) / res).astype(int)
    row = np.round((ys - ys.min()) / res).astype(int)
    img = np.full((row.max() + 1, col.max() + 1), UNKNOWN, dtype=np.uint8)
    img[row[~occ], col[~occ]] = FREE
    img[row[occ], col[occ]] = OCCUPIED  # occupied wins, same convention as collapse_top_down
    return img


def save_comparison_png(ours: np.ndarray, theirs: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 10))
    fig.suptitle("Same bag, same filters, same resolution -- collapsed across Z for comparison\n"
                 "(DEBUG visualization only, not a pipeline deliverable)")
    axes[0].imshow(ours, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
    axes[0].set_title("Our dense-grid implementation")
    axes[0].set_axis_off()
    axes[1].imshow(theirs, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
    axes[1].set_title("Real OctoMap (octomap-python)")
    axes[1].set_axis_off()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid-txt", type=Path, default=Path("occupancy_grid.txt"),
                     help="Path to the text grid written by build_occupancy_grid.py")
    ap.add_argument("--bt", type=Path, default=Path("octomap_checkpoint.bt"),
                     help="Path to the real-OctoMap binary tree written by compare_octomap.py")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"),
                     help="Directory to write PNGs into")
    ap.add_argument("--compare", action="store_true",
                     help="Also render the side-by-side comparison against octomap_checkpoint.bt")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    state, meta = read_text_grid(args.grid_txt)
    resolution = meta.get("resolution_xy")
    top_down = collapse_top_down(state)

    save_grid_png(top_down, args.out_dir / "occupancy_grid.png",
                  "2D Occupancy Grid (log-odds)", resolution)
    save_grid_png(crop_to_observed(top_down), args.out_dir / "occupancy_grid_cropped.png",
                  "2D Occupancy Grid (cropped to observed area)", resolution)

    if args.compare:
        if not args.bt.exists():
            print(f"{args.bt} not found -- run src/compare_octomap.py first to produce it.")
        else:
            height_band = meta.get("height_band", (0.05, 1.40))
            theirs = octomap_top_down(args.bt, height_band)
            if theirs is not None:
                save_comparison_png(top_down, theirs, args.out_dir / "comparison_side_by_side.png")


if __name__ == "__main__":
    main()
