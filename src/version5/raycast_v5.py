"""
Two-level Numba JIT ray casting — the V5 hot path.

For each LiDAR ray from origin to endpoint:

  Phase 1 — Coarse FREE  (bulk of the ray, far from surfaces)
    Step in COARSE voxel space (20 cm steps).
    Updates the COARSE hash table with L_FREE.
    Covers fine steps [0 … n_fine - NEAR_VOXELS).

  Phase 2 — Fine FREE  (near-surface zone, last NEAR_VOXELS fine steps)
    Step in FINE voxel space (5 cm steps).
    Updates the FINE hash table with L_FREE.

  Phase 3 — Fine OCCUPIED  (endpoint only)
    Updates the FINE hash table with L_OCC.

Operation count vs V2 (12 m ray, 5 cm fine resolution):
  V2  : 240 fine steps  + 1 endpoint  = 241 hash updates
  V5  :  58 coarse steps + 6 fine free + 1 endpoint = 65 hash updates
  Reduction: ~3.7× fewer hash table operations per ray.

Paper reference:
  Müller et al. (2022) "Instant Neural Graphics Primitives with a
  Multiresolution Hash Encoding" — we borrow the multi-resolution
  hash grid structure without the neural network.
"""
import numpy as np
import numba

from .hash_map import ht_update, pack_key
from .config   import (
    COARSE_TABLE_MASK, FINE_TABLE_MASK,
    L_FREE, L_OCC, L_MIN, L_MAX,
    NEAR_VOXELS, COARSE_FACTOR,
    N_LAYERS_FINE, N_LAYERS_COARSE_MAX,
)


@numba.njit(cache=True)
def process_scan_v5(
    origin_vox_fine  : np.ndarray,    # (3,) int64 [vy, vx, vz] FINE coords
    endpoints_vox_fine: np.ndarray,   # (N, 3) int64 FINE coords
    coarse_keys      : np.ndarray,
    coarse_vals      : np.ndarray,
    fine_keys        : np.ndarray,
    fine_vals        : np.ndarray,
    coarse_mask      : int,
    fine_mask        : int,
    l_free           : np.float32,
    l_occ            : np.float32,
    l_min            : np.float32,
    l_max            : np.float32,
    near_voxels      : int,
    cf               : int,
    n_layers_fine    : int,
    n_layers_coarse  : int,
):
    oy = origin_vox_fine[0]
    ox = origin_vox_fine[1]
    oz = origin_vox_fine[2]

    # Coarse origin (integer division — floor towards -inf in Python/Numba)
    coy = oy // cf
    cox = ox // cf
    coz = oz // cf

    n_rays = endpoints_vox_fine.shape[0]

    for i in range(n_rays):
        ey = endpoints_vox_fine[i, 0]
        ex = endpoints_vox_fine[i, 1]
        ez = endpoints_vox_fine[i, 2]

        dy = float(ey - oy)
        dx = float(ex - ox)
        dz = float(ez - oz)

        dist_fine = (dy * dy + dx * dx + dz * dz) ** 0.5
        n_fine = int(dist_fine)
        if n_fine < 1:
            n_fine = 1

        # ---- Phase 1: coarse free-space ------------------------------------
        # Covers fine steps [0, coarse_end_fine) stepped at coarse resolution.
        coarse_end_fine = n_fine - near_voxels

        if coarse_end_fine > 0:
            # World point (in fine voxel coords) where coarse phase ends
            t_end = float(coarse_end_fine) / float(n_fine)
            py = float(oy) + t_end * dy
            px = float(ox) + t_end * dx
            pz = float(oz) + t_end * dz

            # Convert to coarse voxel indices
            cey = int(py) // cf
            cex = int(px) // cf
            cez = int(pz) // cf

            cdy = float(cey - coy)
            cdx = float(cex - cox)
            cdz = float(cez - coz)
            cdist = (cdy * cdy + cdx * cdx + cdz * cdz) ** 0.5
            n_coarse = int(cdist)
            if n_coarse < 1:
                n_coarse = 1

            inv_nc = 1.0 / float(n_coarse)

            for k in range(n_coarse):
                t  = float(k) * inv_nc
                vy = int(round(float(coy) + t * cdy))
                vx = int(round(float(cox) + t * cdx))
                vz = int(round(float(coz) + t * cdz))
                if vz < 0 or vz > n_layers_coarse:
                    continue
                pk = pack_key(vy, vx, vz)
                ht_update(coarse_keys, coarse_vals, pk,
                          l_free, l_min, l_max, coarse_mask)

        # ---- Phase 2: fine free (near-surface zone) ------------------------
        fine_start = n_fine - near_voxels
        if fine_start < 0:
            fine_start = 0

        inv_nf = 1.0 / float(n_fine)

        for k in range(fine_start, n_fine):
            t  = float(k) * inv_nf
            vy = int(round(float(oy) + t * dy))
            vx = int(round(float(ox) + t * dx))
            vz = int(round(float(oz) + t * dz))
            if vz < 0 or vz > n_layers_fine - 1:
                continue
            pk = pack_key(vy, vx, vz)
            ht_update(fine_keys, fine_vals, pk,
                      l_free, l_min, l_max, fine_mask)

        # ---- Phase 3: occupied endpoint ------------------------------------
        if 0 <= ez <= n_layers_fine - 1:
            pk = pack_key(ey, ex, ez)
            ht_update(fine_keys, fine_vals, pk,
                      l_occ, l_min, l_max, fine_mask)


def warmup(coarse_keys, coarse_vals, fine_keys, fine_vals):
    """Trigger Numba JIT compilation before the live scan loop."""
    origin    = np.zeros(3, dtype=np.int64)
    endpoints = np.array([[20, 20, 10]], dtype=np.int64)
    process_scan_v5(
        origin, endpoints,
        coarse_keys, coarse_vals,
        fine_keys, fine_vals,
        COARSE_TABLE_MASK, FINE_TABLE_MASK,
        L_FREE, L_OCC, L_MIN, L_MAX,
        NEAR_VOXELS, COARSE_FACTOR,
        N_LAYERS_FINE, N_LAYERS_COARSE_MAX,
    )
    print("  [V5 Numba] JIT compilation complete.")
