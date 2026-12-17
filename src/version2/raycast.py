"""
Numba JIT ray-casting + hash-table update — the hot path.

`process_scan()` is the single function called once per LiDAR scan.
It replaces the entire raycast_free_voxels_3d() + np.add.at() block
from v1, compiled to native machine code via Numba.

Algorithm: same step-sampled DDA as v1 (fair comparison), but the
inner loop over steps and over rays runs in compiled C-speed code
with direct O(1) hash-table updates instead of the O(n log n) sort.
"""
import numpy as np
import numba

from .hash_map import ht_update, pack_key
from .config   import TABLE_MASK, L_FREE, L_OCC, L_MIN, L_MAX


@numba.njit(cache=True)
def process_scan(
    origin_vox  : np.ndarray,   # shape (3,) int64: [vy, vx, vz]
    endpoints_vox: np.ndarray,  # shape (N, 3) int64: [vy, vx, vz] per ray
    keys        : np.ndarray,   # hash table — keys
    vals        : np.ndarray,   # hash table — values
    mask        : int,          # TABLE_MASK
    l_free      : np.float32,
    l_occ       : np.float32,
    l_min       : np.float32,
    l_max       : np.float32,
):
    """
    For every ray from `origin_vox` to each endpoint:
      - Mark all voxels along the ray as FREE  (+l_free)
      - Mark the endpoint voxel as OCCUPIED    (+l_occ)
    All updates go directly into the hash table — no intermediate arrays.
    """
    oy = origin_vox[0]
    ox = origin_vox[1]
    oz = origin_vox[2]
    n_rays = endpoints_vox.shape[0]

    for i in range(n_rays):
        ey = endpoints_vox[i, 0]
        ex = endpoints_vox[i, 1]
        ez = endpoints_vox[i, 2]

        dy = float(ey - oy)
        dx = float(ex - ox)
        dz = float(ez - oz)

        dist   = (dy * dy + dx * dx + dz * dz) ** 0.5
        n_steps = int(dist)
        if n_steps < 1:
            n_steps = 1

        inv_n = 1.0 / n_steps

        # --- free voxels along the ray (excluding endpoint) ---
        for k in range(n_steps):
            t  = k * inv_n
            vy = int(round(oy + t * dy))
            vx = int(round(ox + t * dx))
            vz = int(round(oz + t * dz))
            # skip voxels outside the valid Z band
            if vz < 0 or vz > 26:
                continue
            pk = pack_key(vy, vx, vz)
            ht_update(keys, vals, pk, l_free, l_min, l_max, mask)

        # --- occupied endpoint ---
        if 0 <= ez <= 26:
            pk = pack_key(ey, ex, ez)
            ht_update(keys, vals, pk, l_occ, l_min, l_max, mask)


def warmup():
    """
    Trigger Numba JIT compilation before the live scan loop starts.
    Compiling on the first real scan would add a ~5 s one-time delay;
    calling warmup() during initialisation hides that cost.
    """
    from .config import TABLE_SIZE, EMPTY_KEY
    dummy_keys = np.full(64, EMPTY_KEY, dtype=np.int64)
    dummy_vals = np.zeros(64, dtype=np.float32)
    origin    = np.zeros(3, dtype=np.int64)
    endpoints = np.ones((1, 3), dtype=np.int64)
    process_scan(origin, endpoints, dummy_keys, dummy_vals,
                 63, L_FREE, L_OCC, L_MIN, L_MAX)
    print("  [Numba] JIT compilation complete.")
