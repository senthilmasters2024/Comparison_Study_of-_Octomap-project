"""
Sliding-window tile manager.

Divides the map into TILE_SIZE_M × TILE_SIZE_M tiles.  Only tiles within
WINDOW_HALF_M of the current robot position are kept in the hash table
(in RAM).  Tiles that leave the window are archived to disk as .npz files
and reloaded automatically if the robot returns to that area.

This keeps RAM usage bounded regardless of total environment size, which
is the key property needed for a laptop-based live mapper.

                  ┌──────────────────────────────┐
   tiles on disk  │  ┌────────────────────┐      │
   (archived)     │  │   ACTIVE WINDOW    │ RAM  │
                  │  │     (in hash       │      │
                  │  │      table)   🤖   │      │
                  │  └────────────────────┘      │
                  └──────────────────────────────┘
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np

from .config import (
    RESOLUTION, Z_RESOLUTION, HEIGHT_MIN,
    TILE_SIZE_M, TILE_VOXELS,
    WINDOW_HALF_M,
    TABLE_MASK, EMPTY_KEY,
)
from .hash_map import ht_update, pack_key


class SlidingWindowManager:
    """
    Tracks which tiles are active and manages archive/load operations.

    Parameters
    ----------
    keys, vals : np.ndarray
        The shared hash table arrays (modified in-place).
    tile_dir : Path
        Directory where archived tile .npz files are written.
    x_min, y_min : float
        World-coordinate origin (same as v1 — from trajectory bounds).
    """

    def __init__(self, keys: np.ndarray, vals: np.ndarray,
                 tile_dir: Path, x_min: float, y_min: float):
        self._keys     = keys
        self._vals     = vals
        self._tile_dir = Path(tile_dir)
        self._tile_dir.mkdir(parents=True, exist_ok=True)
        self._x_min    = x_min
        self._y_min    = y_min

        # Set of (tile_iy, tile_ix) currently loaded in the hash table
        self._active: set[tuple[int, int]] = set()

        # Window radius in tile units (ceil so we always cover the full range)
        self._half_tiles = int(np.ceil(WINDOW_HALF_M / TILE_SIZE_M))

        # Robot tile position — initialised on first update_center call
        self._center_tile: tuple[int, int] | None = None

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def update_center(self, robot_x: float, robot_y: float):
        """
        Call after every scan with the robot's current world position.
        Evicts tiles that have left the window and loads tiles that
        have entered it (if previously archived on disk).
        """
        new_cx = int((robot_x - self._x_min) / TILE_SIZE_M)
        new_cy = int((robot_y - self._y_min) / TILE_SIZE_M)
        new_center = (new_cy, new_cx)

        if new_center == self._center_tile:
            return  # robot still in same tile — nothing to do

        self._center_tile = new_center
        h = self._half_tiles

        needed: set[tuple[int, int]] = set()
        for dy in range(-h, h + 1):
            for dx in range(-h, h + 1):
                needed.add((new_cy + dy, new_cx + dx))

        to_evict = self._active - needed
        to_load  = needed - self._active

        for tile in to_evict:
            self._evict(tile)
        for tile in to_load:
            self._load(tile)

        self._active = needed

    @property
    def n_active_tiles(self) -> int:
        return len(self._active)

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _tile_path(self, tile: tuple[int, int]) -> Path:
        return self._tile_dir / f"tile_{tile[0]}_{tile[1]}.npz"

    def _evict(self, tile: tuple[int, int]):
        """Extract tile's entries from hash table → save to disk → clear slots."""
        tile_iy, tile_ix = tile
        keys, vals = self._keys, self._vals

        # Find slots belonging to this tile (vectorised NumPy — not in hot path)
        active = keys != EMPTY_KEY
        pk     = keys[active]
        vys    = (pk >> np.int64(32)).astype(np.int64)
        vxs    = ((pk >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.int64)
        in_tile = (
            (vys // TILE_VOXELS == tile_iy) &
            (vxs // TILE_VOXELS == tile_ix)
        )

        if not in_tile.any():
            return  # nothing to archive

        tile_keys = pk[in_tile]
        tile_vals = vals[active][in_tile]

        # Save (append to existing archive if robot revisits the tile)
        path = self._tile_path(tile)
        if path.exists():
            old = np.load(path)
            tile_keys = np.concatenate([old["keys"], tile_keys])
            tile_vals = np.concatenate([old["vals"], tile_vals])
            # deduplicate — last write wins (most recent log-odds)
            _, idx = np.unique(tile_keys, return_index=True)
            tile_keys, tile_vals = tile_keys[idx], tile_vals[idx]

        np.savez_compressed(path, keys=tile_keys, vals=tile_vals)

        # Clear the slots in the hash table
        # We cannot just zero them because linear-probe chains may span them.
        # Simplest safe approach: mark as empty and re-insert surviving entries.
        self._rebuild_without(tile_iy, tile_ix)

    def _load(self, tile: tuple[int, int]):
        """Load a previously archived tile from disk into the hash table."""
        path = self._tile_path(tile)
        if not path.exists():
            return  # tile never observed — nothing to load

        data = np.load(path)
        tile_keys = data["keys"]
        tile_vals = data["vals"].astype(np.float32)

        from .config import L_MIN, L_MAX
        for i in range(len(tile_keys)):
            ht_update(self._keys, self._vals,
                      tile_keys[i], tile_vals[i],
                      L_MIN, L_MAX, TABLE_MASK)

    def _rebuild_without(self, excl_tile_iy: int, excl_tile_ix: int):
        """
        Remove all entries belonging to (excl_tile_iy, excl_tile_ix) from the
        hash table by rebuilding it from the surviving entries.
        Called only during tile eviction — not in the per-scan hot path.
        """
        keys, vals = self._keys, self._vals
        active = keys != EMPTY_KEY
        pk  = keys[active].copy()
        pv  = vals[active].copy()

        vys = (pk >> np.int64(32)).astype(np.int64)
        vxs = ((pk >> np.int64(8)) & np.int64(0xFFFFFF)).astype(np.int64)
        keep = ~(
            (vys // TILE_VOXELS == excl_tile_iy) &
            (vxs // TILE_VOXELS == excl_tile_ix)
        )

        # Reset table and re-insert survivors
        keys[:] = EMPTY_KEY
        vals[:] = 0.0

        from .config import L_MIN, L_MAX
        for i in range(keep.sum()):
            ht_update(keys, vals, pk[keep][i], pv[keep][i],
                      L_MIN, L_MAX, TABLE_MASK)
