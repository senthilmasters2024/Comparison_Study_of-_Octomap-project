"""
Numba JIT hash table for V5 — identical logic to V2 but with separate
coarse and fine table sizes defined in config.py.

Key bit layout (int64) — same as V2, works for both coarse and fine indices:
  bits 63-32  →  vy  (Y voxel index)
  bits 31- 8  →  vx  (X voxel index)
  bits  7- 0  →  vz  (Z layer index)

Coarse indices are simply the fine indices divided by COARSE_FACTOR, so the
same pack/unpack functions work for both tables.
"""
import numpy as np
import numba

from .config import (
    COARSE_TABLE_SIZE, COARSE_TABLE_MASK,
    FINE_TABLE_SIZE,   FINE_TABLE_MASK,
    EMPTY_KEY, L_MIN, L_MAX,
    RESOLUTION_FINE, Z_RESOLUTION_FINE, HEIGHT_MIN,
    RESOLUTION_COARSE, COARSE_FACTOR,
)


# ---------------------------------------------------------------------------
# Table allocation
# ---------------------------------------------------------------------------

def make_coarse_table():
    keys = np.full(COARSE_TABLE_SIZE, EMPTY_KEY, dtype=np.int64)
    vals = np.zeros(COARSE_TABLE_SIZE, dtype=np.float32)
    return keys, vals


def make_fine_table():
    keys = np.full(FINE_TABLE_SIZE, EMPTY_KEY, dtype=np.int64)
    vals = np.zeros(FINE_TABLE_SIZE, dtype=np.float32)
    return keys, vals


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
# Hash function
# ---------------------------------------------------------------------------

@numba.njit(cache=True, inline='always')
def _hash_slot(packed_key: np.int64, mask: int) -> int:
    h = packed_key
    h ^= h >> np.int64(17)
    h ^= h << np.int64(31)
    h ^= h >> np.int64(8)
    return int(h) & mask


# ---------------------------------------------------------------------------
# Core operations  (Numba JIT)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def ht_update(keys, vals, packed_key, delta, l_min, l_max, mask):
    """Add delta to log-odds for packed_key; create entry if absent. O(1) avg."""
    slot = _hash_slot(packed_key, mask)
    while True:
        k = keys[slot]
        if k == np.int64(-1):
            keys[slot] = packed_key
            v = delta
            if v < l_min: v = l_min
            if v > l_max: v = l_max
            vals[slot] = v
            return
        if k == packed_key:
            v = vals[slot] + delta
            if v < l_min: v = l_min
            if v > l_max: v = l_max
            vals[slot] = v
            return
        slot = (slot + 1) & mask


@numba.njit(cache=True)
def ht_get(keys, vals, packed_key, mask):
    """Return log-odds for packed_key, or 0.0 if absent."""
    slot = _hash_slot(packed_key, mask)
    while True:
        k = keys[slot]
        if k == np.int64(-1):
            return np.float32(0.0)
        if k == packed_key:
            return vals[slot]
        slot = (slot + 1) & mask


# ---------------------------------------------------------------------------
# Stats helpers (Python level)
# ---------------------------------------------------------------------------

def table_stats(keys, vals, label=""):
    active = keys != EMPTY_KEY
    active_vals = vals[active]
    return {
        "label"          : label,
        "total_slots"    : len(keys),
        "active_entries" : int(active.sum()),
        "occupied_voxels": int((active_vals > 0).sum()),
        "free_voxels"    : int((active_vals < 0).sum()),
        "load_pct"       : round(100.0 * active.sum() / len(keys), 2),
        "ram_mb"         : round((keys.nbytes + vals.nbytes) / 1e6, 2),
    }


def export_fine_occupied_xyz(fine_keys, fine_vals, x_min, y_min):
    """Return (x, y, z) world coords of all occupied fine voxels."""
    mask = (fine_keys != EMPTY_KEY) & (fine_vals > 0)
    pk   = fine_keys[mask]
    vys  = (pk >> np.int64(32)).astype(np.int64)
    vxs  = ((pk >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.int64)
    vzs  = (pk & np.int64(0xFF)).astype(np.int64)
    x = x_min  + (vxs + 0.5) * RESOLUTION_FINE
    y = y_min  + (vys + 0.5) * RESOLUTION_FINE
    z = HEIGHT_MIN + (vzs + 0.5) * Z_RESOLUTION_FINE
    return x, y, z


def export_fine_free_xy(fine_keys, fine_vals, x_min, y_min):
    """Return (x, y) world coords of all confirmed-free fine voxels."""
    mask = (fine_keys != EMPTY_KEY) & (fine_vals < 0)
    pk   = fine_keys[mask]
    vys  = (pk >> np.int64(32)).astype(np.int64)
    vxs  = ((pk >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.int64)
    x = x_min + (vxs + 0.5) * RESOLUTION_FINE
    y = y_min + (vys + 0.5) * RESOLUTION_FINE
    return x, y


def export_coarse_free_xy(coarse_keys, coarse_vals, x_min, y_min):
    """Return (x, y) world coords of all confirmed-free coarse voxels."""
    mask = (coarse_keys != EMPTY_KEY) & (coarse_vals < 0)
    pk   = coarse_keys[mask]
    vys  = (pk >> np.int64(32)).astype(np.int64)
    vxs  = ((pk >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.int64)
    x = x_min + (vxs + 0.5) * RESOLUTION_COARSE
    y = y_min + (vys + 0.5) * RESOLUTION_COARSE
    return x, y
