# C++ OctoMap Setup & Usage — Individual Project

**Frankfurt University of Applied Sciences, M.Sc. Information Technology**
**Supervisor: Prof. Dr. Peter Nauth**

This document explains how the C++ OctoMap library was set up locally on
Windows, built from source, and used to generate an octree map from real
indoor LiDAR data recorded for this thesis.

---

## 1. What is OctoMap?

OctoMap is an open-source C++ library for 3D occupancy mapping using
**octrees** — a tree data structure where each node covers a cube of 3D
space and can be split into 8 smaller child cubes.

It was published in:
> Hornung et al., *"OctoMap: An Efficient Probabilistic 3D Mapping Framework
> Based on Octrees"*, Autonomous Robots, 2013.

OctoMap is the **reference implementation** used in this thesis to validate
and compare our custom Python occupancy grid implementations against.

Official source: https://github.com/OctoMap/octomap

---

## 2. Prerequisites

To build OctoMap from source on Windows, the following tools are required:

### CMake
- **What it is:** A cross-platform build system generator for C++ projects.
  It does not compile code itself — it reads a `CMakeLists.txt` file and
  generates the build files for your platform (Visual Studio `.sln` on Windows,
  `Makefile` on Linux/Mac).
- **Download:** https://cmake.org/download/
- Version used: CMake 3.x

### Visual Studio Build Tools (MSVC)
- **What it is:** Microsoft's C++ compiler (MSVC) bundled with Visual Studio.
  It reads the Visual Studio project files that CMake generates and produces
  the actual `.exe` and `.dll` binary files.
- **Download:** Visual Studio 2022 (Community or Build Tools)
  — select the **"Desktop development with C++"** workload during install
- This provides `cl.exe` (the compiler) and `MSBuild`

---

## 3. Getting the OctoMap Source Code

The OctoMap source was cloned from the official GitHub repository into
the `octomap-cpp/` folder inside this project:

```
octomap-project/
└── octomap-cpp/         ← official OctoMap source code lives here
    ├── octomap/         ← core C++ library + tools (graph2tree, etc.)
    ├── dynamicEDT3D/    ← companion distance field library
    ├── octovis/         ← 3D visualiser
    └── CMakeLists.txt   ← top-level build configuration
```

---

## 4. Building OctoMap on Windows (CMake + MSVC)

All commands run in a **Developer Command Prompt for VS 2022** (or PowerShell
with the MSVC environment loaded). From the project root:

### Step 1 — Create the build directory
```powershell
cd octomap-cpp
mkdir build
cd build
```

### Step 2 — Run CMake to generate Visual Studio project files
```powershell
cmake .. -G "Visual Studio 17 2022" -A x64
```

What this does:
- Reads `octomap-cpp/CMakeLists.txt`
- Generates `octomap-distribution.sln` and all `.vcxproj` files inside `build/`
- Configured for 64-bit Windows (x64)

### Step 3 — Build in Release mode
```powershell
cmake --build . --config Release
```

What this does:
- Calls MSBuild on the generated solution
- Compiles all OctoMap C++ source files
- Produces the executables and libraries in `build/octomap/Release/`

### What gets produced after the build

```
octomap-cpp/build/octomap/Release/
├── graph2tree.exe       ← the tool used for this thesis
├── octomap.dll          ← the OctoMap runtime library
├── octomath.dll         ← the OctoMap math library
├── convert_octree.exe
├── compare_octrees.exe
├── simple_example.exe
└── ...
```

The key executable for this thesis is **`graph2tree.exe`** — it reads a scan
graph file (point clouds + poses) and builds a binary octree from them.

---

## 5. Preparing the Thesis Data for graph2tree.exe

`graph2tree.exe` expects input in OctoMap's own binary `.graph` format.
Our thesis data is a **ROS2 bag** file (`.db3` + `metadata.yaml`) recorded
with a RoboSense LiDAR sensor — a format OctoMap cannot read directly.

A Python bridge script was written to convert the bag:

```
src/bag_to_octomap_graph.py
```

### What this script does

1. Reads the ROS2 bag using the `rosbags` Python library (no ROS2 install needed)
2. Extracts 3D point clouds from the `/rslidar_points` topic
3. Extracts robot poses from the `/tf` topic (odometry)
4. Applies filters:
   - Self-hit filter: removes points that hit the robot's own body
   - Height band: keeps only points between 0.05 m and 1.40 m (removes floor/ceiling)
   - Max range: discards points beyond 12 m
   - Subsampling: every 2nd scan, every 3rd point (keeps runtime manageable)
5. Encodes each scan + pose in OctoMap's binary format
   (reverse-engineered from OctoMap's `ScanGraph.cpp` source)
6. Writes `outputs/thesis_scan.graph`

### Running the bridge script

```powershell
# From project root, with venv active
$env:BAG_PATH = "E:\my_thesis_run"
python src\bag_to_octomap_graph.py
```

Output: `outputs/thesis_scan.graph` — **433.9 MB**, containing 1,039 scans
with their 3D point clouds and sensor poses.

---

## 6. Running graph2tree.exe on the Thesis Data

```powershell
cd octomap-cpp\build\octomap\Release

.\graph2tree.exe `
  -i "..\..\..\..\outputs\thesis_scan.graph" `
  -o thesis_tree.bt `
  -res 0.1
```

### What each argument means

| Argument | Value | Meaning |
|---|---|---|
| `-i` | `thesis_scan.graph` | Input: the scan graph file with our LiDAR data |
| `-o` | `thesis_tree.bt` | Output: the binary compressed octree file |
| `-res` | `0.1` | Voxel resolution: 0.1 m per cell |

### What happens inside graph2tree.exe (entry point)

**File:** `octomap-cpp/octomap/src/graph2tree.cpp`
**Entry point:** `int main(int argc, char** argv)` at line 106

Step by step:

1. **Line 198** — `graph->readBinary(graphFilename)`
   Reads `thesis_scan.graph` into memory — loads all 1,039 scans with their
   3D point clouds and sensor poses.

2. **Lines 213–222** — Transform loop
   Applies each scan's pose (from `/tf`) to move points from sensor-local
   coordinates into world coordinates.

3. **Line 237** — `new OcTree(0.1)`
   Creates an empty octree at 0.1 m resolution.

4. **Line 255** — `tree->insertPointCloud(scan, pose, maxrange, ...)`
   **This is where our LiDAR points enter the octree.**
   For each scan, OctoMap performs **exact Bresenham 3D ray traversal**:
   - Casts a ray from the sensor position to each point endpoint
   - Every voxel the ray passes through → marked **Free** (log-odds decreases)
   - The endpoint voxel → marked **Occupied** (log-odds increases)
   - Probability clamped between 0.1192 and 0.971 (OctoMap defaults)

5. **Line 289–301** — `tree->write(...)` / `tree->writeBinary(...)`
   Writes the final octree files.

---

## 7. Output Files

All output files land in `octomap-cpp/build/octomap/Release/` after running
`graph2tree.exe`:

| File | Size | Description |
|---|---|---|
| `thesis_tree.bt` | **0.13 MB** | Binary compressed octree — max-likelihood, pruned. This is the main result. |
| `thesis_tree.bt.ot` | 1.84 MB | Full octree with all probability values |
| `thesis_tree.bt_ml.ot` | ~1 MB | Max-likelihood pruned octree |

The `.bt` file achieves **3,300:1 compression** relative to the 433.9 MB input
scan graph, because OctoMap's octree pruning merges 8 child nodes that all have
the same occupancy value into a single parent node.

Copies are also stored at `outputs/` for reference:
- `outputs/thesis_tree.bt`
- `outputs/thesis_tree_readable.pcd` — occupied voxels exported as a point cloud
- `outputs/thesis_tree_occupied.pcd` — occupied voxels only

---

## 8. Results from the C++ OctoMap Run

| Metric | Value |
|---|---|
| Scans processed | 1,039 |
| Total leaf nodes | 452,241 |
| Total tree nodes | 574,579 |
| Tree depth | 16 levels |
| Occupied voxels | 92,766 |
| Free voxels | 359,475 |
| RAM used during processing | **17.0 MB** |
| Equivalent dense grid (OctoMap estimate) | 39.7 MB |
| `.bt` file size on disk | **0.13 MB** |
| Total processing time | **~57 seconds** |

The octree uses **17.0 MB RAM** — compared to 61.1 MB for our Python dense grid
over the same data. This is the concrete, measured demonstration of the
octree memory advantage described in the OctoMap paper.

---

## 9. Visualising the Output

The `.bt` file can be opened in:
- **octovis** — OctoMap's own 3D viewer (built alongside `graph2tree.exe`)
- **RViz** — the standard ROS visualiser (requires ROS)
- Our custom Python scripts (`src/visualize.py`, `src/visualize_octomap_output.py`)

Top-down map views are in:
- `outputs/octomap_cpp_map_views.png`
- `outputs/comparison_side_by_side.png` — our Python map vs C++ OctoMap side by side
- `outputs/topdown_comparison.png` — all three implementations together

---

## 10. Summary

```
ROS2 bag (1.9 GB, /rslidar_points + /tf)
         |
         |  src/bag_to_octomap_graph.py
         |  (Python bridge — reads bag, applies filters, re-encodes)
         v
outputs/thesis_scan.graph  (434 MB — 1,039 scans + poses)
         |
         |  graph2tree.exe -i thesis_scan.graph -o thesis_tree.bt -res 0.1
         |  (C++ OctoMap — Bresenham ray casting + log-odds octree)
         v
thesis_tree.bt  (0.13 MB — compressed octree, 17 MB in RAM)
```

The C++ OctoMap application was built locally from the official source using
**CMake** to generate the Visual Studio project and **MSVC** to compile it.
`graph2tree.exe` is the only C++ binary we run — it serves as the reference
implementation against which our custom Python implementations are compared.
