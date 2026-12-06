#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 3A Planning of StrataCobot (SC) Theme (eYRC 2026-27).
*  It subscribes to /map, /odom, and /package_lifted, plans an optimal collision-free
*  path for each of the 3 legs of the lap using A* search with line-of-sight shortcutting,
*  publishes each path on /ebot_path (TRANSIENT_LOCAL), requests the ore package via
*  /spawn_ore_package at the ore drop pose, waits at the arm stop pose until the package
*  is lifted, and drives back to home.
*
*****************************************************************************************
'''

# Team ID:          3124
# Author List:		Kushal, Manav
# Filename:		    task3A_planning.py
# Functions:        wrap_angle, main
# Nodes:            Publishing Topics  - [ /ebot_path ]
#                   Subscribing Topics - [ /map, /odom, /package_lifted ]
#                   Service Clients    - [ /spawn_ore_package ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import heapq
import cv2
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_msgs.msg import Bool
from std_srvs.srv import Trigger


##################### TASK CONSTANTS #######################

map_topic = '/map'
path_topic = '/ebot_path'
odom_topic = '/odom'
lifted_topic = '/package_lifted'
spawn_service = '/spawn_ore_package'
map_frame = 'map'

# The three points of the lap: (x, y) in metres and yaw in radians, in the map frame.
home_pose = (0.0, 0.0, 0.0)
ore_drop_pose = (6.0, 1.9, 0.0)
arm_pose = (0.0, 1.9, 3.14159)

# The lap, as (start, end) of each step, in the order they are driven.
steps = [
    (home_pose, ore_drop_pose),     # step 1: then request the ore package
    (ore_drop_pose, arm_pose),      # step 2: handover to arm
    (arm_pose, home_pose),          # step 3: return home after package is lifted
]

# Obstacle inflation radius (meters) around rocks
INFLATION_RADIUS_M = 0.360


def wrap_angle(angle):
    '''
    Description:    Normalizes angle to [-pi, pi]

    Args:
        angle (float): Angle in radians

    Returns:
        float: Normalized angle in [-pi, pi]
    '''
    return math.atan2(math.sin(angle), math.cos(angle))


##################### CLASS DEFINITION #######################

class Task3APlanner(Node):
    '''
    ___CLASS___

    Description:    Class that reads the map, plans an optimal path for each leg of the lap,
                    publishes it on /ebot_path, requests the ore package at the ore drop pose,
                    waits for package removal at the arm pose, and drives back home.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class Task3APlanner
        '''
        super().__init__(
            'ebot_planner_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        ############ Topic SUBSCRIPTIONS ############

        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.lifted_sub = self.create_subscription(Bool, lifted_topic, self.liftedcb, latched)

        ############ Topic PUBLISHERS ############

        self.path_pub = self.create_publisher(Path, path_topic, latched)

        ############ Service CLIENTS ############

        self.spawn_client = self.create_client(Trigger, spawn_service)

        ############ Constructor VARIABLES/OBJECTS ############

        plan_rate = 0.1  # seconds
        self.timer = self.create_timer(plan_rate, self.process_planning)

        self.grid = None
        self.occupied_mask = None
        self.costmap = None
        self.odom = None
        self.curr_x = None
        self.curr_y = None
        self.curr_yaw = None
        self.curr_linear_vel = 0.0
        self.curr_angular_vel = 0.0

        self.step = 0
        self.path_published = False
        self.cached_paths = {}
        self.precompute_done = False
        self.ore_requested = False
        self.ore_spawned = False
        self.arm_pose_reached = False
        self.package_lifted = False
        self.home_pose_reached = False
        self.home_reach_time = None
        self.task_completed = False

        self.get_logger().info('Task 3A Planner node initialized. Waiting for /map and /odom...')


    def liftedcb(self, msg: Bool):
        '''
        Description:    Callback when /package_lifted is received from arm manipulation node.

        Args:
            msg (Bool): True when arm has lifted package off the deck
        '''
        if msg.data and not self.package_lifted:
            self.package_lifted = True
            self.get_logger().info('*** RECEIVED /package_lifted: Package is confirmed off eBot deck! ***')


    def _build_costmap(self, inflation_radius):
        '''
        Description:    Builds inflated obstacle costmap from raw occupancy grid
                        with the given inflation radius, clearing inflation around
                        the 3 fixed waypoint destinations.

        Args:
            inflation_radius (float): Radius in meters to inflate obstacles

        Returns:
            np.ndarray: 2D binary costmap (1=occupied, 0=free)
        '''
        res = self.grid.info.resolution
        origin_x = self.grid.info.origin.position.x
        origin_y = self.grid.info.origin.position.y
        height = self.grid.info.height
        width = self.grid.info.width

        k_radius = int(math.ceil(inflation_radius / res))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_radius + 1, 2 * k_radius + 1))
        inflated = cv2.dilate(self.occupied_mask, kernel)

        costmap = np.where(self.occupied_mask > 0, 1, inflated).astype(np.uint8)

        clear_radius_cells = int(math.ceil(0.30 / res))
        for pt in [home_pose, ore_drop_pose, arm_pose]:
            gc = int((pt[0] - origin_x) / res)
            gr = int((pt[1] - origin_y) / res)
            for dr in range(-clear_radius_cells, clear_radius_cells + 1):
                for dc in range(-clear_radius_cells, clear_radius_cells + 1):
                    nr, nc = gr + dr, gc + dc
                    if 0 <= nr < height and 0 <= nc < width:
                        if self.occupied_mask[nr, nc] == 0:
                            costmap[nr, nc] = 0

        return costmap


    def mapcb(self, data):
        '''
        Description:    Callback function for the map topic.
                        Stores the occupancy grid and builds the inflated costmap.

        Args:
            data (OccupancyGrid): The arena, one value per cell
        '''
        if self.grid is not None:
            return

        self.grid = data
        width = data.info.width
        height = data.info.height
        res = data.info.resolution
        origin_x = data.info.origin.position.x
        origin_y = data.info.origin.position.y

        self.get_logger().info(
            f'Received map: {width}x{height} at res {res:.3f} m/cell, origin ({origin_x:.3f}, {origin_y:.3f})'
        )

        raw_grid = np.array(data.data, dtype=np.int8).reshape((height, width))
        self.occupied_mask = (raw_grid > 50).astype(np.uint8)

        self.costmap = self._build_costmap(INFLATION_RADIUS_M)
        self.get_logger().info(f'Inflated costmap built with radius {INFLATION_RADIUS_M} m.')


    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic.
                        Stores current robot pose and velocities.

        Args:
            data (Odometry): Pose and velocity of the base
        '''
        self.odom = data
        pos = data.pose.pose.position
        self.curr_x = pos.x
        self.curr_y = pos.y

        q = data.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.curr_yaw = math.atan2(siny_cosp, cosy_cosp)

        self.curr_linear_vel = math.hypot(data.twist.twist.linear.x, data.twist.twist.linear.y)
        self.curr_angular_vel = abs(data.twist.twist.angular.z)


    def _line_of_sight_clear(self, p1, p2, costmap=None):
        '''
        Description:    Checks whether the straight line segment between two grid cells
                        is completely free of obstacles in the costmap.

        Args:
            p1 (tuple): Starting grid coordinates (col, row)
            p2 (tuple): Ending grid coordinates (col, row)
            costmap (np.ndarray): Costmap to check against

        Returns:
            bool: True if line is clear of obstacles, False otherwise
        '''
        cm = self.costmap if costmap is None else costmap
        c1, r1 = p1
        c2, r2 = p2
        dist = math.hypot(c2 - c1, r2 - r1)
        if dist < 1.0:
            return cm[r1, c1] == 0 and cm[r2, c2] == 0

        steps = max(2, int(math.ceil(dist / 2.0)))
        for i in range(steps + 1):
            t = i / steps
            c = int(round(c1 + t * (c2 - c1)))
            r = int(round(r1 + t * (r2 - r1)))
            if cm[r, c] > 0:
                return False
        return True


    def _prune_path(self, raw_path, costmap=None):
        '''
        Description:    Shortcuts grid-step A* path using bidirectional line-of-sight string pulling.

        Args:
            raw_path (list): List of grid tuples [(col, row), ...]
            costmap (np.ndarray): Costmap to check against

        Returns:
            list: Pruned list of key waypoint tuples [(col, row), ...]
        '''
        if len(raw_path) <= 2:
            return raw_path

        def _forward_greedy(path):
            pruned = [path[0]]
            curr_idx = 0
            n = len(path)
            while curr_idx < n - 1:
                furthest_idx = curr_idx + 1
                for check_idx in range(n - 1, curr_idx, -1):
                    if self._line_of_sight_clear(path[curr_idx], path[check_idx], costmap):
                        furthest_idx = check_idx
                        break
                pruned.append(path[furthest_idx])
                curr_idx = furthest_idx
            return pruned

        fwd = _forward_greedy(raw_path)
        bwd = list(reversed(_forward_greedy(list(reversed(raw_path)))))

        def _calc_len(pts):
            return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))

        best = fwd if _calc_len(fwd) <= _calc_len(bwd) else bwd

        improved = True
        while improved:
            improved = False
            i = 0
            while i < len(best) - 2:
                if self._line_of_sight_clear(best[i], best[i + 2], costmap):
                    best.pop(i + 1)
                    improved = True
                else:
                    i += 1

        return best


    def _metric_los(self, p1, p2, costmap):
        '''
        Description:    Checks whether straight metric segment is free of obstacles.

        Args:
            p1 (tuple): (x, y) start point
            p2 (tuple): (x, y) end point
            costmap (np.ndarray): 2D obstacle grid

        Returns:
            bool: True if line is free of obstacles
        '''
        origin_x = self.grid.info.origin.position.x
        origin_y = self.grid.info.origin.position.y
        res = self.grid.info.resolution
        height, width = costmap.shape
        x1, y1 = p1
        x2, y2 = p2
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 0.005:
            return True
        steps = max(2, int(math.ceil(dist / 0.005)))
        for i in range(steps + 1):
            t = i / steps
            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)
            c = int((x - origin_x) / res)
            r = int((y - origin_y) / res)
            if 0 <= c < width and 0 <= r < height:
                if costmap[r, c] > 0:
                    return False
            else:
                return False
        return True


    def _tighten_path(self, pts, costmap, iterations=5):
        '''
        Description:    Pulls waypoints taut towards chord midpoints against obstacle contours.

        Args:
            pts (list): Metric points [(x, y), ...]
            costmap (np.ndarray): 2D obstacle grid
            iterations (int): Optimization passes

        Returns:
            list: Taut metric points [(x, y), ...]
        '''
        if len(pts) <= 2:
            return pts

        pts = [list(p) for p in pts]
        for _ in range(iterations):
            i = 1
            while i < len(pts) - 1:
                p_prev = pts[i - 1]
                p_curr = pts[i]
                p_next = pts[i + 1]

                if self._metric_los(p_prev, p_next, costmap):
                    pts.pop(i)
                    continue

                mx = 0.5 * (p_prev[0] + p_next[0])
                my = 0.5 * (p_prev[1] + p_next[1])
                vx = mx - p_curr[0]
                vy = my - p_curr[1]

                best_shift = 0.0
                for alpha in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]:
                    test_p = (p_curr[0] + alpha * vx, p_curr[1] + alpha * vy)
                    if self._metric_los(p_prev, test_p, costmap) and self._metric_los(test_p, p_next, costmap):
                        best_shift = alpha
                        break

                if best_shift > 0.0:
                    pts[i] = [p_curr[0] + best_shift * vx, p_curr[1] + best_shift * vy]
                i += 1

        return [tuple(p) for p in pts]


    def _astar_search(self, start, end, costmap):
        '''
        Description:    Runs A* path search on a given binary costmap.

        Args:
            start (tuple): (x, y, yaw) start pose
            end (tuple):   (x, y, yaw) goal pose
            costmap (np.ndarray): 2D binary obstacle grid

        Returns:
            list: Dense metric waypoints [(x, y), ...], or None if no path found
        '''
        origin_x = self.grid.info.origin.position.x
        origin_y = self.grid.info.origin.position.y
        res = self.grid.info.resolution
        width = self.grid.info.width
        height = self.grid.info.height

        start_col = int((start[0] - origin_x) / res)
        start_row = int((start[1] - origin_y) / res)
        end_col = int((end[0] - origin_x) / res)
        end_row = int((end[1] - origin_y) / res)

        start_col = max(0, min(width - 1, start_col))
        start_row = max(0, min(height - 1, start_row))
        end_col = max(0, min(width - 1, end_col))
        end_row = max(0, min(height - 1, end_row))

        # Use 4-cell (2 cm) coarse A* stride first for ~50x speedup on 0.005 m grid
        raw_grid_path = None
        for stride in (4, 1):
            s_col = (start_col // stride) * stride if stride > 1 else start_col
            s_row = (start_row // stride) * stride if stride > 1 else start_row
            e_col = (end_col // stride) * stride if stride > 1 else end_col
            e_row = (end_row // stride) * stride if stride > 1 else end_row

            open_set = []
            h0 = math.hypot(e_col - s_col, e_row - s_row)
            heapq.heappush(open_set, (h0, 0.0, s_col, s_row))

            came_from = {}
            g_score = {(s_col, s_row): 0.0}

            d = stride
            d_diag = stride * math.sqrt(2.0)
            actions = [
                (d, 0, d), (-d, 0, d), (0, d, d), (0, -d, d),
                (d, d, d_diag), (-d, d, d_diag),
                (d, -d, d_diag), (-d, -d, d_diag),
            ]

            found = False
            while open_set:
                _, current_g, col, row = heapq.heappop(open_set)

                if col == e_col and row == e_row:
                    found = True
                    break

                if current_g > g_score.get((col, row), float('inf')):
                    continue

                for dc, dr, move_cost in actions:
                    nc, nr = col + dc, row + dr
                    if 0 <= nc < width and 0 <= nr < height:
                        if costmap[nr, nc] > 0:
                            continue
                        if stride > 1 and costmap[row + dr // 2, col + dc // 2] > 0:
                            continue
                        tentative_g = current_g + move_cost
                        if tentative_g < g_score.get((nc, nr), float('inf')):
                            g_score[(nc, nr)] = tentative_g
                            came_from[(nc, nr)] = (col, row)
                            h = math.hypot(e_col - nc, e_row - nr)
                            heapq.heappush(open_set, (tentative_g + h, tentative_g, nc, nr))

            if found:
                curr = (e_col, e_row)
                raw_grid_path = [ (end_col, end_row), curr ] if curr != (end_col, end_row) else [curr]
                while curr in came_from:
                    curr = came_from[curr]
                    raw_grid_path.append(curr)
                if raw_grid_path[-1] != (start_col, start_row):
                    raw_grid_path.append((start_col, start_row))
                raw_grid_path.reverse()
                break

        if raw_grid_path is None:
            return None

        pruned_grid_path = self._prune_path(raw_grid_path, costmap)

        key_metric_points = [
            (origin_x + (c + 0.5) * res, origin_y + (r + 0.5) * res)
            for c, r in pruned_grid_path
        ]
        key_metric_points[0] = (start[0], start[1])
        key_metric_points[-1] = (end[0], end[1])

        taut_points = self._tighten_path(key_metric_points, costmap)

        dense_points = [taut_points[0]]
        ds = 0.05
        for i in range(len(taut_points) - 1):
            p1 = taut_points[i]
            p2 = taut_points[i + 1]
            seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            num_steps = max(1, int(math.ceil(seg_len / ds)))
            for s in range(1, num_steps + 1):
                t = s / num_steps
                dense_points.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))

        dense_points[0] = (start[0], start[1])
        dense_points[-1] = (end[0], end[1])
        return dense_points


    def plan_path(self, start, end):
        '''
        Description:    Plans optimal collision-free path between start and end poses.

        Args:
            start (tuple): (x, y, yaw)
            end (tuple): (x, y, yaw)

        Returns:
            list: Dense waypoints [(x, y), ...]
        '''
        for r in [INFLATION_RADIUS_M, INFLATION_RADIUS_M - 0.04, INFLATION_RADIUS_M - 0.08]:
            cm = self.costmap if r == INFLATION_RADIUS_M else self._build_costmap(r)
            pts = self._astar_search(start, end, cm)
            if pts is not None:
                total_len = sum(math.hypot(pts[i+1][0] - pts[i][0], pts[i+1][1] - pts[i][1]) for i in range(len(pts)-1))
                self.get_logger().info(f'Plan found from {start[:2]} to {end[:2]}: length {total_len:.3f} m')
                return pts

        self.get_logger().error(f'No path found between {start[:2]} and {end[:2]}!')
        return None


    def publish_path(self, points, start, end):
        '''
        Description:    Publishes planned waypoints as nav_msgs/Path on /ebot_path.

        Args:
            points (list): [(x, y), ...]
            start (tuple): (x, y, yaw)
            end (tuple):   (x, y, yaw)
        '''
        if not points:
            return

        path = Path()
        path.header.frame_id = map_frame
        path.header.stamp = self.get_clock().now().to_msg()

        n_pts = len(points)
        for i, (px, py) in enumerate(points):
            pose = PoseStamped()
            pose.header.frame_id = map_frame
            pose.header.stamp = path.header.stamp
            pose.pose.position.x = float(px)
            pose.pose.position.y = float(py)
            pose.pose.position.z = 0.0

            if i == 0:
                yaw = start[2]
            elif i == n_pts - 1:
                yaw = end[2]
            else:
                next_x, next_y = points[i + 1]
                yaw = math.atan2(next_y - py, next_x - px)

            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0

            path.poses.append(pose)

        self.path_pub.publish(path)
        self.get_logger().info(
            f'Published path on {path_topic} for Step {self.step + 1} with {len(path.poses)} poses.'
        )


    def _spawn_done_cb(self, future):
        '''
        Description:    Callback when /spawn_ore_package service future completes.

        Args:
            future: Service response future
        '''
        try:
            response = future.result()
            if response.success:
                self.get_logger().info(f'*** SUCCESS: Ore package spawned onto eBot: "{response.message}" ***')
                self.ore_spawned = True
            else:
                self.get_logger().warn(f'Ore package spawn returned false: "{response.message}". Retrying...')
                self.ore_requested = False
        except Exception as e:
            self.get_logger().error(f'Spawn ore service call exception: {e}')
            self.ore_requested = False


    def request_ore_package(self):
        '''
        Description:    Calls /spawn_ore_package when standing still at the ore drop pose.
        '''
        if not self.spawn_client.service_is_ready():
            self.get_logger().info('Waiting for /spawn_ore_package service to be available...')
            return

        self.ore_requested = True
        self.get_logger().info('Calling /spawn_ore_package service...')
        req = Trigger.Request()
        future = self.spawn_client.call_async(req)
        future.add_done_callback(self._spawn_done_cb)


    def process_planning(self):
        '''
        Description:    Timer callback running at 10 Hz orchestrating step-by-step path planning and handover.
        '''
        if self.costmap is None or self.curr_x is None or self.curr_yaw is None:
            return

        if self.task_completed:
            return

        start_pose, end_pose = steps[self.step]
        end_x, end_y, end_yaw = end_pose

        # 1. Publish current step's path if not yet published (using precomputed cache when available)
        if not self.path_published:
            points = self.cached_paths.pop(self.step, None)
            if points is None:
                points = self.plan_path(start_pose, end_pose)
            if points is not None:
                self.publish_path(points, start_pose, end_pose)
                self.path_published = True
        elif not self.precompute_done and self.costmap is not None:
            # Precompute next uncached future step while eBot is already rolling
            next_k = next((k for k in range(self.step + 1, len(steps)) if k not in self.cached_paths), None)
            if next_k is None:
                self.precompute_done = True
            else:
                s_p, e_p = steps[next_k]
                pts = self.plan_path(s_p, e_p)
                if pts is not None:
                    self.cached_paths[next_k] = pts
                self.get_logger().info(
                    f'Step {self.step + 1} path active. Waiting for follower to reach ({end_x:.2f}, {end_y:.2f})...'
                )
            return

        # 2. Monitor follower's progress toward end pose
        dist_to_end = math.hypot(end_x - self.curr_x, end_y - self.curr_y)

        if self.step in (0, 1):
            yaw_err = min(
                abs(wrap_angle(self.curr_yaw - 0.0)),
                abs(wrap_angle(self.curr_yaw - math.pi))
            )
        else:
            yaw_err = abs(wrap_angle(self.curr_yaw - 0.0))

        is_at_goal = (dist_to_end <= 0.28) and (yaw_err <= 0.15)
        is_standing_still = (self.curr_linear_vel < 0.08) and (self.curr_angular_vel < 0.08)

        if is_at_goal and is_standing_still:
            # End of Step 1: Request ore package
            if self.step == 0:
                if not self.ore_spawned:
                    if not self.ore_requested:
                        self.request_ore_package()
                    return
                self.get_logger().info('Ore package is on board. Proceeding to Step 2 (Drive to Arm)...')
                self.step = 1
                self.path_published = False

            # End of Step 2: Arrived beside Arm. Wait until package is lifted off deck!
            elif self.step == 1:
                if not self.arm_pose_reached:
                    self.arm_pose_reached = True
                    self.get_logger().info(
                        '*** EBOT STOPPED BESIDE ARM CELL! Waiting for arm to lift package off deck... ***'
                    )

                # eBot stays where it stopped until package is off its deck
                if not self.package_lifted:
                    return

                self.get_logger().info(
                    '*** HANDOVER COMPLETE: Package lifted! Clear to return home. Proceeding to Step 3... ***'
                )
                self.step = 2
                self.path_published = False

            # End of Step 3: Complete lap!
            elif self.step == 2:
                if not self.home_pose_reached:
                    self.home_pose_reached = True
                    self.home_reach_time = self.get_clock().now()
                    self.get_logger().info('Home pose reached! Holding standstill at Home for evaluator...')
                    return

                elapsed_sec = (self.get_clock().now() - self.home_reach_time).nanoseconds / 1e9
                if elapsed_sec < 2.0:
                    return

                self.task_completed = True
                self.get_logger().info(
                    '\n'
                    '=================================================================\n'
                    '*** TASK 3A FULL RUN COMPLETED SUCCESSFULLY! ***\n'
                    'eBot has returned to Home and stood still.\n'
                    '=================================================================\n'
                )


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function initializing and running the Task 3A planner node.
    '''
    rclpy.init(args=sys.argv)
    node = Task3APlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
