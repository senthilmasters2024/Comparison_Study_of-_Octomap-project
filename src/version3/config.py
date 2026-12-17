"""
Version-3 configuration — 2D mapping with ground removal + scan matching.
Resolution and log-odds match v1/v2 exactly so all three are comparable.
"""
import numpy as np

# ---- Voxel resolution (same as v1/v2 for fair comparison) ----------------
RESOLUTION = 0.05          # metres per cell, x/y only (2D map)

# ---- Sensor limits (same as v1/v2) ----------------------------------------
MAX_RANGE = 12.0

# ---- Log-odds (OctoMap defaults, same as v1/v2) ---------------------------
L_OCC  = np.float32( np.log(0.7   / 0.3   ))   # +0.8473
L_FREE = np.float32( np.log(0.4   / 0.6   ))   # -0.4055
L_MIN  = np.float32( np.log(0.1192/ 0.8808))   # -2.0
L_MAX  = np.float32( np.log(0.971 / 0.029 ))   # +3.5

# ---- Subsampling (same as v1/v2) ------------------------------------------
SCAN_STRIDE  = 2
POINT_STRIDE = 3

# ---- Static sensor offset (from /tf_static) --------------------------------
import numpy as _np
BASE_FOOTPRINT_TO_RSLIDAR = _np.array([0.065, -0.0125, 0.92875 + 0.1305])

# ---- Ground removal (RANSAC) -----------------------------------------------
# Initial coarse Z band applied before RANSAC (fast pre-filter, odom frame)
COARSE_Z_MIN     = -0.10   # slightly below ground (handles sensor tilt)
COARSE_Z_MAX     =  1.60   # above typical ceiling obstacles

RANSAC_ITER      = 50      # RANSAC iterations for plane fitting
RANSAC_THRESH    = 0.04    # inlier distance threshold (metres)
GROUND_MIN_ABOVE = 0.08    # keep points >= 8 cm above fitted plane (ignore floor noise)
GROUND_MAX_ABOVE = 1.25    # keep points <= 1.25 m above fitted plane (ignore ceiling)

# ---- Scan matching ---------------------------------------------------------
# Only start matching once the map has accumulated enough data
MATCH_START_SCAN = 20

# Coarse search: ±0.45 m in x/y, ±0.15 rad (~8.6°) in theta
MATCH_COARSE_XY    = 0.45
MATCH_COARSE_STEP  = 0.15
MATCH_COARSE_THETA = 0.15
MATCH_COARSE_TSTEP = 0.05

# Fine search around coarse best: ±0.15 m, ±0.06 rad (~3.4°)
MATCH_FINE_XY      = 0.15
MATCH_FINE_STEP    = 0.03
MATCH_FINE_THETA   = 0.06
MATCH_FINE_TSTEP   = 0.01
