"""
Shared configuration — all values match build_occupancy_grid.py (v1)
so both versions are directly comparable.
"""
import numpy as np

# --- Voxel resolution (metres) -------------------------------------------
RESOLUTION   = 0.05
Z_RESOLUTION = 0.05
HEIGHT_MIN   = 0.05
HEIGHT_MAX   = 1.40
N_LAYERS     = int(np.ceil((HEIGHT_MAX - HEIGHT_MIN) / Z_RESOLUTION))  # 27

# --- Sensor limits --------------------------------------------------------
MAX_RANGE = 12.0          # clip beams beyond this (metres)

# --- Log-odds (identical to OctoMap defaults used in v1) -----------------
L_OCC  = np.float32(np.log(0.7 / 0.3))          # +0.8473
L_FREE = np.float32(np.log(0.4 / 0.6))          # -0.4055
L_MIN  = np.float32(np.log(0.1192 / 0.8808))    # -2.0
L_MAX  = np.float32(np.log(0.971  / 0.029))     # +3.5

# --- Subsampling (same as v1 for fair comparison) ------------------------
SCAN_STRIDE  = 2
POINT_STRIDE = 3

# --- Self-hit filter (same as v1) ----------------------------------------
SELF_HIT_BEARING_MIN = 30.0
SELF_HIT_BEARING_MAX = 140.0
SELF_HIT_MAX_RANGE   = 1.4

# --- Static sensor offsets (from /tf_static) -----------------------------
import numpy as _np
BASE_FOOTPRINT_TO_RSLIDAR = _np.array([0.065, -0.0125, 0.92875 + 0.1305])

# --- Sliding window (v2 specific) ----------------------------------------
# Active window kept in RAM = robot position ± WINDOW_HALF_M
WINDOW_HALF_M  = MAX_RANGE + 2.0   # 14 m each side → 28 m × 28 m active area

# Tile size for archive/load on disk
TILE_SIZE_M    = 4.0                          # metres per tile side
TILE_VOXELS    = int(TILE_SIZE_M / RESOLUTION)  # 80 voxels per tile side

# --- Hash table (v2 specific) --------------------------------------------
# 2^21 = 2,097,152 slots.  At ~560 k active voxels load factor ≈ 27 %.
TABLE_BITS = 21
TABLE_SIZE = 1 << TABLE_BITS        # 2,097,152
TABLE_MASK = TABLE_SIZE - 1
EMPTY_KEY  = np.int64(-1)           # sentinel for an empty slot
