#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 3B Navigation of StrataCobot (SC) Theme (eYRC 2026-27).
*  It subscribes to /ebot_path (TRANSIENT_LOCAL), /odom, and /scan (2D LiDAR), tracks the
*  planned path for each leg using a high-speed lookahead pure-pursuit controller, performs
*  reactive LiDAR obstacle nudging against displaced rocks while strictly maintaining
*  cross-track deviation within the allowed 0.5m path tolerance, aligns precisely at the
*  destination, and brings the rover to a complete standstill.
*
*****************************************************************************************
'''

# Team ID:          3124
# Author List:		Kushal, Manav
# Filename:		    task3B_navigation.py
# Functions:        wrap_angle, main
# Nodes:            Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /odom, /scan ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import numpy as np
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy


##################### TASK CONSTANTS #######################

path_topic = '/ebot_path'
odom_topic = '/odom'
scan_topic = '/scan'
cmd_topic = '/cmd_vel'

# Velocity limits for skid-steer rover
max_linear_mps = 0.60
max_angular_rps = 1.40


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

class Task3BNavigation(Node):
    '''
    ___CLASS___

    Description:    Class that drives the eBot along each planned path published on
                    /ebot_path, tracking waypoints smoothly at high speed, reactively clearing
                    displaced rocks via LiDAR within path tolerances, and stopping precisely at the end pose.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class Task3BNavigation
        '''
        super().__init__(
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic SUBSCRIPTIONS ############

        path_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, path_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scancb, 10)

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05  # 20 Hz
        self.timer = self.create_timer(control_rate, self.process_navigation)

        self.route = None
        self.route_points = []
        self.odom = None
        self.curr_x = None
        self.curr_y = None
        self.curr_yaw = None
        self.scan = None

        self.target_end_x = None
        self.target_end_y = None
        self.target_end_yaw = None

        self.current_wp_idx = 0
        self.arrived_at_goal = False
        self.completed = False

        # Controller thresholds
        self.lookahead_dist = 0.42
        self.goal_reached_dist = 0.20
        self.goal_yaw_tol = 0.12

        self.get_logger().info('Task 3B Navigation node initialized. Waiting for /ebot_path, /odom, and /scan...')


    def pathcb(self, data):
        '''
        Description:    Callback function for the route topic.
                        Stores new path when published for each step.

        Args:
            data (Path): Incoming path message
        '''
        if not data.poses:
            return

        new_end_x = data.poses[-1].pose.position.x
        new_end_y = data.poses[-1].pose.position.y

        if self.target_end_x is not None and self.target_end_y is not None:
            dist_change = math.hypot(new_end_x - self.target_end_x, new_end_y - self.target_end_y)
            if dist_change < 0.20 and not self.completed:
                return

        self.route = data
        self.route_points = [(p.pose.position.x, p.pose.position.y) for p in data.poses]
        self.target_end_x = new_end_x
        self.target_end_y = new_end_y

        q = data.poses[-1].pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.target_end_yaw = math.atan2(siny_cosp, cosy_cosp)

        self.current_wp_idx = 0
        self.arrived_at_goal = False
        self.completed = False

        self.get_logger().info(
            f'Received new path on {path_topic}: {len(self.route_points)} waypoints '
            f'leading to destination ({self.target_end_x:.2f}, {self.target_end_y:.2f}) '
            f'with target yaw {self.target_end_yaw:.2f} rad.'
        )


    def odomcb(self, data):
        '''
        Description:    Callback function for odometry.
                        Extracts position (x, y) and yaw.

        Args:
            data (Odometry): Current odometry message
        '''
        self.odom = data
        pos = data.pose.pose.position
        self.curr_x = pos.x
        self.curr_y = pos.y

        q = data.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.curr_yaw = math.atan2(siny_cosp, cosy_cosp)


    def scancb(self, data: LaserScan):
        '''
        Description:    Callback receiving 2D LiDAR ranges for reactive collision avoidance.

        Args:
            data (LaserScan): LaserScan message
        '''
        self.scan = data


    def stop_robot(self):
        '''
        Description:    Stops the eBot by publishing zero velocities.
        '''
        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.angular.z = 0.0
        self.cmd_pub.publish(cmd)


    def compute_lidar_avoidance(self):
        '''
        Description:    Computes reactive steering offset and speed scaling from 2D LiDAR
                        to clear obstacles standing slightly off the map while keeping
                        the vehicle within allowable path corridor.

        Returns:
            tuple: (avoid_w, speed_scale)
        '''
        if self.scan is None:
            return 0.0, 1.0

        ranges = self.scan.ranges
        n_samples = len(ranges)
        if n_samples == 0:
            return 0.0, 1.0

        angle_min = self.scan.angle_min
        angle_inc = self.scan.angle_increment

        avoid_w = 0.0
        min_front_dist = 999.0
        danger_dist = 0.45  # meters from sensor
        critical_dist = 0.28

        # Sample every 4th beam for fast processing
        for i in range(0, n_samples, 4):
            r = ranges[i]
            if math.isnan(r) or math.isinf(r) or r < 0.15 or r > danger_dist:
                continue

            angle = angle_min + i * angle_inc
            # Only consider forward +/- 65 degree arc
            if abs(angle) > 1.15:
                continue

            x = r * math.cos(angle)
            y = r * math.sin(angle)

            # Check if obstacle is directly along vehicle forward swath
            if x > 0.08 and abs(y) < 0.28:
                if r < min_front_dist:
                    min_front_dist = r

                # Repulsive bias away from obstacle lateral position y
                weight = (danger_dist - r) / (danger_dist - critical_dist + 1e-4)
                weight = max(0.0, min(1.0, weight))
                # If obstacle is to the left (y > 0), steer right (negative w); vice-versa
                bias_dir = -1.0 if y > 0.0 else 1.0
                avoid_w += bias_dir * 0.45 * weight

        # Bound steering avoidance offset
        avoid_w = max(-0.50, min(0.50, avoid_w))

        # Speed scaling: slow down if obstacle is directly ahead
        if min_front_dist < danger_dist:
            speed_scale = max(0.40, min(1.0, (min_front_dist - 0.20) / (danger_dist - 0.20)))
        else:
            speed_scale = 1.0

        return avoid_w, speed_scale


    def process_navigation(self):
        '''
        Description:    Periodic control loop (20 Hz) driving eBot along active path
                        with reactive obstacle avoidance and precise arrival alignment.
        '''
        if self.route is None or self.curr_x is None or self.curr_yaw is None:
            return

        if self.completed:
            self.stop_robot()
            return

        dist_to_final = math.hypot(self.target_end_x - self.curr_x, self.target_end_y - self.curr_y)

        # 1. Latch arrival (for arm pose, bring eBot within 0.06 m so arm reaches package easily)
        is_arm_pose = (abs(self.target_end_x - 0.0) < 0.20 and abs(self.target_end_y - 1.9) < 0.20)
        arrival_dist = 0.06 if is_arm_pose else 0.20
        if dist_to_final <= arrival_dist:
            self.arrived_at_goal = True

        if self.arrived_at_goal:
            # Determine valid target yaw for destination
            is_ore_or_arm = (self.target_end_x > 3.0) or (self.target_end_y > 1.0)
            if is_ore_or_arm:
                err_0 = abs(wrap_angle(self.curr_yaw - 0.0))
                err_pi = abs(wrap_angle(self.curr_yaw - math.pi))
                if err_0 <= err_pi:
                    yaw_error = err_0
                    target_yaw = 0.0
                else:
                    yaw_error = err_pi
                    target_yaw = math.pi if self.curr_yaw >= 0.0 else -math.pi
            else:
                yaw_error = abs(wrap_angle(self.curr_yaw - 0.0))
                target_yaw = 0.0

            if yaw_error <= 0.12:
                self.stop_robot()
                self.completed = True
                self.get_logger().info(
                    f'*** Step destination reached! Standstill at ({self.curr_x:.2f}, {self.curr_y:.2f}) '
                    f'dist error {dist_to_final:.3f} m, yaw error {yaw_error:.3f} rad. ***'
                )
                return
            else:
                delta = wrap_angle(target_yaw - self.curr_yaw)
                turn_speed = float(np.clip(2.8 * delta, -1.15, 1.15))
                if abs(turn_speed) < 0.22 and abs(delta) > 0.03:
                    turn_speed = 0.22 if delta > 0 else -0.22

                cmd = Twist()
                cmd.linear.x = 0.0
                cmd.angular.z = turn_speed
                self.cmd_pub.publish(cmd)
                return

        # 2. Advance waypoint index if intermediate waypoint reached
        n_wps = len(self.route_points)
        while self.current_wp_idx < n_wps - 1:
            wx, wy = self.route_points[self.current_wp_idx]
            d = math.hypot(wx - self.curr_x, wy - self.curr_y)
            if d < 0.35:
                self.current_wp_idx += 1
            else:
                break

        # 3. Find lookahead target point along the path
        target_idx = self.current_wp_idx
        for idx in range(self.current_wp_idx, n_wps):
            lx, ly = self.route_points[idx]
            ld = math.hypot(lx - self.curr_x, ly - self.curr_y)
            target_idx = idx
            if ld >= self.lookahead_dist:
                break

        target_x, target_y = self.route_points[target_idx]

        # In Step 3 (returning to Home along the conveyor), keep lookahead slightly East of X=0
        # to ensure the rover stays comfortably away from the conveyor frame at X <= -0.45m
        if self.target_end_x == 0.0 and self.target_end_y == 0.0 and self.curr_y > 0.50:
            target_x = max(0.06, target_x)

        # 4. Compute heading error to target lookahead point
        dx = target_x - self.curr_x
        dy = target_y - self.curr_y
        goal_heading = math.atan2(dy, dx)
        heading_error = wrap_angle(goal_heading - self.curr_yaw)

        # 5. Compute reactive LiDAR obstacle avoidance adjustment
        avoid_w, speed_scale = self.compute_lidar_avoidance()

        # Check cross-track distance to closest planned waypoint
        closest_path_dist = min(math.hypot(px - self.curr_x, py - self.curr_y) for px, py in self.route_points)
        # If rover is approaching cross-track boundary (>0.32m), attenuate avoidance bias
        if closest_path_dist > 0.32:
            avoid_w *= 0.3

        # 6. Angular and linear velocity control
        if dist_to_final < 0.50:
            max_w = max(0.45, min(max_angular_rps, 2.4 * dist_to_final))
            angular_z = float(np.clip(2.6 * heading_error + avoid_w, -max_w, max_w))
            base_speed = max(0.15, max_linear_mps * (dist_to_final / 0.50)) * speed_scale
            if abs(heading_error) > 0.32:
                linear_x = 0.0
                if abs(angular_z) < 0.25:
                    angular_z = 0.25 if (heading_error + avoid_w) > 0 else -0.25
            else:
                linear_x = float(np.clip(base_speed * max(0.0, math.cos(heading_error)), 0.0, max_linear_mps))
        else:
            angular_z = float(np.clip(2.6 * heading_error + avoid_w, -max_angular_rps, max_angular_rps))
            if abs(heading_error) > 0.38:
                linear_x = 0.0
                if abs(angular_z) < 0.28:
                    angular_z = 0.28 if (heading_error + avoid_w) > 0 else -0.28
            else:
                heading_factor = max(0.0, math.cos(heading_error)) ** 2
                linear_x = float(np.clip(max_linear_mps * heading_factor * speed_scale, 0.0, max_linear_mps))

        cmd = Twist()
        cmd.linear.x = linear_x
        cmd.angular.z = angular_z
        self.cmd_pub.publish(cmd)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function initializing and running the Task 3B navigation node.
    '''
    rclpy.init(args=sys.argv)
    node = Task3BNavigation()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            try:
                node.stop_robot()
            except Exception:
                pass
            node.destroy_node()
            try:
                rclpy.shutdown()
            except Exception:
                pass
        else:
            try:
                node.destroy_node()
            except Exception:
                pass


if __name__ == '__main__':
    main()
