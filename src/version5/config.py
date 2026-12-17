"""
Version-5 configuration — Multi-Resolution Hash Grid.

Core idea (Müller et al. 2022, Instant-NGP):
  Use DIFFERENT resolutions for different parts of the map:
    - Free space (most of the ray)   → coarse  20 cm voxels  (64x fewer than fine)
    - Near surfaces + occupied       → fine     5 cm voxels  (same as V2)

This directly mimics what OctoMap's octree does (coarsening large empty
regions) but with two flat Numba-JIT hash tables instead of a pointer tree.

All log-odds parameters match OctoMap defaults and V1/V2 exactly so
results are directly comparable.
"""
import numpy as np

# ---- Resolutions -----------------------------------------------------------
RESOLUTION_FINE   = 0.05                           # metres per fine voxel (X/Y)
Z_RESOLUTION_FINE = 0.05                           # metres per fine voxel (Z)
COARSE_FACTOR     = 4                              # fine voxels per coarse voxel side
RESOLUTION_COARSE = RESOLUTION_FINE * COARSE_FACTOR  # 0.20 m

# ---- Height band (same as V1/V2) ------------------------------------------
HEIGHT_MIN    = 0.05
HEIGHT_MAX    = 1.40
N_LAYERS_FINE = int(np.ceil((HEIGHT_MAX - HEIGHT_MIN) / Z_RESOLUTION_FINE))  # 27
# Max coarse Z index (fine layer // COARSE_FACTOR):
N_LAYERS_COARSE_MAX = (N_LAYERS_FINE - 1) // COARSE_FACTOR                   # 6

# ---- Sensor limits (same as V1/V2) ----------------------------------------
MAX_RANGE = 12.0

# ---- Log-odds (OctoMap defaults, same as V1/V2) ---------------------------
L_OCC  = np.float32(np.log(0.7   / 0.3   ))   # +0.8473
L_FREE = np.float32(np.log(0.4   / 0.6   ))   # -0.4055
L_MIN  = np.float32(np.log(0.1192/ 0.8808))   # -2.0
L_MAX  = np.float32(np.log(0.971 / 0.029 ))   # +3.5

# ---- Subsampling (same as V1/V2 for fair comparison) ----------------------
SCAN_STRIDE  = 2
POINT_STRIDE = 3

# ---- Self-hit filter (same as V1/V2) --------------------------------------
SELF_HIT_BEARING_MIN = 30.0
SELF_HIT_BEARING_MAX = 140.0
SELF_HIT_MAX_RANGE   = 1.4

# ---- Static sensor offset (from /tf_static) --------------------------------
import numpy as _np
BASE_FOOTPRINT_TO_RSLIDAR = _np.array([0.065, -0.0125, 0.92875 + 0.1305])

# ---- Near-surface threshold -----------------------------------------------
# Last NEAR_VOXELS fine steps before the endpoint switch to fine resolution.
# 6 × 5cm = 30cm near-surface zone stored at full 5cm detail.
# Everything beyond 30cm from a surface uses 20cm coarse cells.
NEAR_VOXELS = 6

# ---- Hash table sizes ------------------------------------------------------
# Coarse table: free space (20cm voxels)
#   Building ~25×35m → coarse grid 125×175×7 ≈ 153k cells
#   Expected active (mostly free): ~60k entries
#   2^18 = 262,144 slots → ~23% load factor → 3.1 MB
COARSE_TABLE_BITS = 18
COARSE_TABLE_SIZE = 1 << COARSE_TABLE_BITS    # 262,144
COARSE_TABLE_MASK = COARSE_TABLE_SIZE - 1

# Fine table: occupied + near-surface free (5cm voxels)
#   ~100k occupied + 6×100k near-surface free ≈ 300k entries (with overlap)
#   2^20 = 1,048,576 slots → ~30% load factor → 12.6 MB
FINE_TABLE_BITS = 20
FINE_TABLE_SIZE = 1 << FINE_TABLE_BITS        # 1,048,576
FINE_TABLE_MASK = FINE_TABLE_SIZE - 1

EMPTY_KEY = np.int64(-1)

# Combined V5 hash table RAM: 3.1 + 12.6 = 15.7 MB
# V2 single table RAM: 2^21 × 12 bytes = 25.2 MB
# OctoMap: 17.0 MB
