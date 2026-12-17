#!/usr/bin/env python3
"""
V5 Multi-Resolution Mapper — ROS2 live node

Subscribes:
  /rslidar_points  (sensor_msgs/PointCloud2)
  /tf, /tf_static  (via tf2_ros)

Publishes every 0.5 s:
  /v5_map    nav_msgs/OccupancyGrid  — top-down 2D map at 10 cm (Nav2-ready)
  /v5_path   nav_msgs/Path           — robot trajectory

--- Bag replay ---
  Terminal 1:  ros2 bag play E:\my_thesis_run --clock
  Terminal 2:  python src/version5/ros2_node.py --ros-args -p use_sim_time:=true
  Terminal 3:  rviz2 -d src/version5/v5_rviz.rviz

--- Live robot ---
  python src/version5/ros2_node.py
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import numpy as np

import rclpy
from rclpy.node     import Node
from rclpy.duration import Duration
from rclpy.time     import Time

import tf2_ros
from tf2_ros import TransformException, ConnectivityException, LookupException, ExtrapolationException

from sensor_msgs.msg  import PointCloud2
from nav_msgs.msg     import OccupancyGrid
from nav_msgs.msg     import Path as NavPath
from geometry_msgs.msg import PoseStamped

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR    = SCRIPT_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from version5.mapper import MultiResMapper
from version5.config import (
    MAX_RANGE, HEIGHT_MIN, HEIGHT_MAX,
    POINT_STRIDE, BASE_FOOTPRINT_TO_RSLIDAR,
    RESOLUTION_FINE,
    SELF_HIT_BEARING_MIN, SELF_HIT_BEARING_MAX, SELF_HIT_MAX_RANGE,
)

# ---------------------------------------------------------------------------
# Map parameters
# ---------------------------------------------------------------------------
# Robot starts at odom origin; map covers ±MAP_HALF_M metres in X and Y.
# Increase if your robot travels further than 30 m from its start pose.
MAP_HALF_M     = 30.0
MAP_ORIGIN_X   = -MAP_HALF_M
MAP_ORIGIN_Y   = -MAP_HALF_M

# OccupancyGrid published at 10 cm — standard for Nav2 global costmap.
# V5 internal mapping stays at 5 cm; we just downsample when publishing.
PUB_RES        = 0.10
MAP_CELLS      = int(2 * MAP_HALF_M / PUB_RES)   # 600 × 600 at default settings

ODOM_FRAME     = "odom"
BASE_FRAME     = "base_footprint"
PUBLISH_HZ     = 2.0   # OccupancyGrid published at 2 Hz


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Unit quaternion → 3×3 rotation matrix."""
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _parse_xyz(msg: PointCloud2) -> np.ndarray:
    """
    Extract XYZ from PointCloud2 and remove robot self-hits.
    Assumes RoboSense format: float32 x,y,z,intensity per point (16-byte stride).
    Returns Nx3 float64 in the sensor frame.
    """
    try:
        pts = np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(-1, 4)
    except ValueError:
        return np.empty((0, 3), dtype=np.float64)

    xyz   = pts[:, :3].astype(np.float64)
    valid = np.isfinite(xyz).all(axis=1)
    xyz   = xyz[valid]
    if len(xyz) == 0:
        return xyz

    # Remove robot self-hits (same filter as offline pipeline)
    r       = np.linalg.norm(xyz, axis=1)
    bearing = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    self_hit = (
        (r < SELF_HIT_MAX_RANGE)
        & (bearing > SELF_HIT_BEARING_MIN)
        & (bearing < SELF_HIT_BEARING_MAX)
    )
    return xyz[~self_hit]


# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class V5MapperNode(Node):

    def __init__(self):
        super().__init__('v5_mapper_node')

        # TF — large cache so bag replay timestamps are always available
        self._tf_buf = tf2_ros.Buffer(cache_time=Duration(seconds=60))
        self._tf_lst = tf2_ros.TransformListener(self._tf_buf, self)

        # V5 mapper — same origin convention as offline pipeline
        self.get_logger().info(
            f"Initialising V5 mapper  "
            f"map={MAP_CELLS}×{MAP_CELLS} cells  "
            f"({MAP_CELLS * PUB_RES:.0f} m × {MAP_CELLS * PUB_RES:.0f} m)  "
            f"origin=({MAP_ORIGIN_X}, {MAP_ORIGIN_Y})"
        )
        self._mapper      = MultiResMapper(MAP_ORIGIN_X, MAP_ORIGIN_Y)
        self._traj: list[tuple[float, float]] = []
        self._scan_times: list[float]         = []
        self._n = 0

        # Subscriber
        self.create_subscription(
            PointCloud2, '/rslidar_points', self._on_scan, 10
        )

        # Publishers
        self._map_pub  = self.create_publisher(OccupancyGrid, '/v5_map',  10)
        self._path_pub = self.create_publisher(NavPath,       '/v5_path', 10)

        # Publish timer
        self.create_timer(1.0 / PUBLISH_HZ, self._publish)

        self.get_logger().info("V5 node ready — waiting for /rslidar_points ...")

    # ------------------------------------------------------------------ scans

    def _on_scan(self, msg: PointCloud2):
        t0 = time.perf_counter()

        # Look up odom ← base_footprint TF at scan timestamp
        try:
            tf = self._tf_buf.lookup_transform(
                ODOM_FRAME, BASE_FRAME,
                Time.from_msg(msg.header.stamp),
                timeout=Duration(seconds=0.5),
            )
        except (TransformException, ConnectivityException,
                LookupException, ExtrapolationException) as exc:
            self.get_logger().warn(f"TF lookup failed: {exc}",
                                   throttle_duration_sec=5.0)
            return

        # Robot pose in odom frame
        tr   = tf.transform.translation
        q    = tf.transform.rotation
        p_bf = np.array([tr.x, tr.y, tr.z])
        r_bf = _quat_to_rot(q.w, q.x, q.y, q.z)

        # Sensor position in odom frame (same static offset as offline code)
        origin = p_bf + r_bf @ BASE_FOOTPRINT_TO_RSLIDAR
        self._traj.append((p_bf[0], p_bf[1]))

        # Parse and subsample points (sensor frame)
        pts = _parse_xyz(msg)[::POINT_STRIDE]
        if len(pts) == 0:
            return

        # Transform sensor frame → odom frame
        pts = pts @ r_bf.T + origin

        # Height band + range filter (identical to offline pipeline)
        rng = np.linalg.norm(pts - origin, axis=1)
        pts = pts[
            (rng < MAX_RANGE)
            & (pts[:, 2] > HEIGHT_MIN)
            & (pts[:, 2] < HEIGHT_MAX)
        ]
        if len(pts) == 0:
            return

        self._mapper.insert_scan(origin, pts)
        self._n += 1
        self._scan_times.append(time.perf_counter() - t0)

        if self._n % 50 == 0:
            avg_ms = float(np.mean(self._scan_times[-50:])) * 1000
            s      = self._mapper.stats()
            self.get_logger().info(
                f"Scan {self._n:4d}  {avg_ms:5.1f} ms/scan  "
                f"occupied={s['fine_occupied_voxels']:,}  "
                f"RAM={s['total_hash_ram_mb']:.1f} MB"
            )

    # ----------------------------------------------------------------- publish

    def _publish(self):
        if self._n == 0:
            return
        now = self.get_clock().now().to_msg()
        self._pub_grid(now)
        self._pub_path(now)

    def _pub_grid(self, stamp):
        """Project V5 fine occupied voxels onto a 2D OccupancyGrid."""
        xs, ys, _ = self._mapper.occupied_xyz()

        # -1 = unknown, 0 = free, 100 = occupied (Nav2 convention)
        grid = np.full(MAP_CELLS * MAP_CELLS, -1, dtype=np.int8)

        cols = ((xs - MAP_ORIGIN_X) / PUB_RES).astype(np.int32)
        rows = ((ys - MAP_ORIGIN_Y) / PUB_RES).astype(np.int32)
        ok   = (rows >= 0) & (rows < MAP_CELLS) & (cols >= 0) & (cols < MAP_CELLS)
        grid[rows[ok] * MAP_CELLS + cols[ok]] = 100

        msg = OccupancyGrid()
        msg.header.stamp               = stamp
        msg.header.frame_id            = ODOM_FRAME
        msg.info.resolution            = float(PUB_RES)
        msg.info.width                 = MAP_CELLS
        msg.info.height                = MAP_CELLS
        msg.info.origin.position.x     = float(MAP_ORIGIN_X)
        msg.info.origin.position.y     = float(MAP_ORIGIN_Y)
        msg.info.origin.orientation.w  = 1.0
        msg.data                       = grid.tolist()
        self._map_pub.publish(msg)

    def _pub_path(self, stamp):
        """Publish robot trajectory as a Path message."""
        path = NavPath()
        path.header.stamp    = stamp
        path.header.frame_id = ODOM_FRAME
        for px, py in self._traj[-1000:]:   # cap at 1000 poses
            ps = PoseStamped()
            ps.header.frame_id       = ODOM_FRAME
            ps.pose.position.x       = float(px)
            ps.pose.position.y       = float(py)
            ps.pose.orientation.w    = 1.0
            path.poses.append(ps)
        self._path_pub.publish(path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = V5MapperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down V5 mapper node.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
