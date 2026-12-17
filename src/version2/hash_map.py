"""
Numba JIT open-addressing hash table for voxel log-odds storage.

Key layout (int64, same bit-packing as v1 sparse_occupancy_grid.py):
  bits 63-32  →  vy  (Y voxel index, absolute)
  bits 31- 8  →  vx  (X voxel index, absolute)
  bits  7- 0  →  vz  (Z layer index, 0-26)

All four inner functions are @numba.njit so they compile to machine code
and can be called from other @numba.njit functions (raycast.py).
"""
import numpy as np
import numba

from .config import TABLE_SIZE, TABLE_MASK, EMPTY_KEY, L_MIN, L_MAX


# ---------------------------------------------------------------------------
# Table allocation (Python level — called once at startup)
# ---------------------------------------------------------------------------

def make_table():
    """Allocate a fresh empty hash table.  Returns (keys, vals)."""
    keys = np.full(TABLE_SIZE, EMPTY_KEY, dtype=np.int64)
    vals = np.zeros(TABLE_SIZE, dtype=np.float32)
    return keys, vals


def reset_table(keys: np.ndarray, vals: np.ndarray):
    """Clear table in-place (reuse allocated memory — no realloc)."""
    keys[:] = EMPTY_KEY
    vals[:] = 0.0


# ---------------------------------------------------------------------------
# Key packing / unpacking  (Numba JIT — callable from other @njit fns)
# ---------------------------------------------------------------------------

@numba.njit(cache=True, inline='always')
def pack_key(vy: int, vx: int, vz: int) -> np.int64:
    return (np.int64(vy) << np.int64(32)) | (np.int64(vx) << np.int64(8)) | np.int64(vz)


@numba.njit(cache=True, inline='always')
def unpack_key(packed: np.int64):
    vy = int(packed >> np.int64(32))
    vx = int((packed >> np.int64(8)) & np.int64(0xFFFFFF))
    vz = int(packed & np.int64(0xFF))
    return vy, vx, vz


# ---------------------------------------------------------------------------
# Hash function  (bit-mixing to reduce clustering)
# ---------------------------------------------------------------------------

@numba.njit(cache=True, inline='always')
def _hash_slot(packed_key: np.int64, mask: int) -> int:
    h = packed_key
    h ^= h >> np.int64(17)
    h ^= h << np.int64(31)
    h ^= h >> np.int64(8)
    return int(h) & mask


# ---------------------------------------------------------------------------
# Core hash-table operations  (Numba JIT — the O(1) hot path)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def ht_update(keys: np.ndarray, vals: np.ndarray,
              packed_key: np.int64, delta: np.float32,
              l_min: np.float32, l_max: np.float32,
              mask: int):
    """Add `delta` to the log-odds for `packed_key`, clamping to [l_min, l_max].
    Creates the entry if it does not exist.  O(1) average via linear probing."""
    slot = _hash_slot(packed_key, mask)
    while True:
        k = keys[slot]
        if k == np.int64(-1):           # empty slot — insert new entry
            keys[slot] = packed_key
            v = delta
            if v < l_min:
                v = l_min
            if v > l_max:
                v = l_max
            vals[slot] = v
            return
        if k == packed_key:             # existing entry — accumulate
            v = vals[slot] + delta
            if v < l_min:
                v = l_min
            if v > l_max:
                v = l_max
            vals[slot] = v
            return
        slot = (slot + 1) & mask        # linear probe


@numba.njit(cache=True)
def ht_get(keys: np.ndarray, vals: np.ndarray,
           packed_key: np.int64, mask: int) -> np.float32:
    """Return log-odds for `packed_key`, or 0.0 if not present."""
    slot = _hash_slot(packed_key, mask)
    while True:
        k = keys[slot]
        if k == np.int64(-1):
            return np.float32(0.0)
        if k == packed_key:
            return vals[slot]
        slot = (slot + 1) & mask


# ---------------------------------------------------------------------------
# Stats helper (Python level — not in hot path)
# ---------------------------------------------------------------------------

def table_stats(keys: np.ndarray, vals: np.ndarray) -> dict:
    """Count occupied / free / empty slots and memory usage."""
    active_mask = keys != EMPTY_KEY
    active_vals = vals[active_mask]
    return {
        "total_slots"   : TABLE_SIZE,
        "active_entries": int(active_mask.sum()),
        "occupied_voxels": int((active_vals > 0).sum()),
        "free_voxels"   : int((active_vals < 0).sum()),
        "load_factor_pct": round(100.0 * active_mask.sum() / TABLE_SIZE, 2),
        "ram_mb"        : round((keys.nbytes + vals.nbytes) / 1e6, 2),
    }


def export_occupied_xyz(keys: np.ndarray, vals: np.ndarray,
                        x_min: float, y_min: float,
                        resolution: float, z_resolution: float,
                        height_min: float):
    """Extract (x, y, z) world coordinates of all occupied voxels."""
    mask  = (keys != EMPTY_KEY) & (vals > 0)
    pk    = keys[mask]
    vys   = (pk >> np.int64(32)).astype(np.int64)
    vxs   = ((pk >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.int64)
    vzs   = (pk & np.int64(0xFF)).astype(np.int64)
    x = x_min     + (vxs + 0.5) * resolution
    y = y_min      + (vys + 0.5) * resolution
    z = height_min + (vzs + 0.5) * z_resolution
    return x, y, z
