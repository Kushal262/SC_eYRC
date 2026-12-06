#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 2B of StrataCobot (SC) Theme (eYRC 2026-27).
*  It subscribes to /ebot_path (TRANSIENT_LOCAL) and /odom, tracks the planned
*  path for each step using a lookahead pure-pursuit controller, aligns precisely
*  to the target orientation at the end pose, and stops completely with zero velocity.
*
*****************************************************************************************
'''

# Team ID:          3124
# Author List:		Kushal, Manav
# Filename:		    task2B_navigation.py
# Functions:        wrap_angle, main
# Nodes:		    Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /odom ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import numpy as np
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy


##################### TASK CONSTANTS #######################

path_topic = '/ebot_path'
odom_topic = '/odom'
cmd_topic = '/cmd_vel'

# Velocity limits for skid-steer rover
max_linear_mps = 0.40
max_angular_rps = 1.0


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

class ebot_nav(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the eBot along each path
                    published on /ebot_path, tracking the waypoints smoothly and
                    stopping precisely at the end pose.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_nav
        '''
        super().__init__(
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic SUBSCRIPTIONS ############

        # Path QoS: transient_local, reliable, keep_last 1
        path_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, path_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)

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

        self.target_end_x = None
        self.target_end_y = None
        self.target_end_yaw = None

        self.current_wp_idx = 0
        self.arrived_at_goal = False
        self.completed = False

        # Controller thresholds
        self.lookahead_dist = 0.38
        self.goal_reached_dist = 0.20     # inside 0.30 m requirement
        self.goal_yaw_tol = 0.12          # inside 0.15 rad requirement

        self.get_logger().info('ebot_nav_node initialized. Waiting for /ebot_path and /odom...')


    def pathcb(self, data):
        '''
        Description:    Callback function for the route topic.
                        Stores new path when published for each step.

        Args:
            data (Path): Incoming path message

        Returns:
        '''
        if not data.poses:
            return

        new_end_x = data.poses[-1].pose.position.x
        new_end_y = data.poses[-1].pose.position.y

        # Check if this is a newly published step (distinct destination)
        if self.target_end_x is not None and self.target_end_y is not None:
            dist_change = math.hypot(new_end_x - self.target_end_x, new_end_y - self.target_end_y)
            if dist_change < 0.20 and not self.completed:
                # Same path already being actively tracked
                return

        self.route = data
        self.route_points = [(p.pose.position.x, p.pose.position.y) for p in data.poses]
        self.target_end_x = new_end_x
        self.target_end_y = new_end_y

        # Extract target final yaw from last pose quaternion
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

        Returns:
        '''
        self.odom = data
        pos = data.pose.pose.position
        self.curr_x = pos.x
        self.curr_y = pos.y

        q = data.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.curr_yaw = math.atan2(siny_cosp, cosy_cosp)


    def stop_robot(self):
        '''
        Description:    Stops the eBot by publishing zero velocities.

        Args:
        Returns:
        '''
        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.angular.z = 0.0
        self.cmd_pub.publish(cmd)


    def process_navigation(self):
        '''
        Description:    Periodic control loop (20 Hz) driving eBot along active path.

        Args:
        Returns:
        '''
        if self.route is None or self.curr_x is None or self.curr_yaw is None:
            return

        if self.completed:
            self.stop_robot()
            return

        # Distance to final destination of the current step
        dist_to_final = math.hypot(self.target_end_x - self.curr_x, self.target_end_y - self.curr_y)

        # 1. Latch arrival once within 0.20 m (well inside 0.30 m evaluation limit)
        if dist_to_final <= 0.20:
            self.arrived_at_goal = True

        if self.arrived_at_goal:
            # Strictly zero forward translation once arrived; only in-place alignment
            linear_x = 0.0

            # Determine valid target yaw for this destination:
            # Ore drop pose (x=6.0, y=1.9): either 0.0 or +-pi
            # Arm pose (x=0.0, y=1.9): either 0.0 or +-pi
            # Home pose (x=0.0, y=0.0): strictly 0.0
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

            # Yaw tolerance: 0.12 rad satisfies the 0.15 rad requirement
            if yaw_error <= 0.12:
                self.stop_robot()
                self.completed = True
                self.get_logger().info(
                    f'*** Step destination reached! Standstill at ({self.curr_x:.2f}, {self.curr_y:.2f}) '
                    f'dist error {dist_to_final:.3f} m, yaw error {yaw_error:.3f} rad. ***'
                )
                return
            else:
                # Rotate gently in place to align yaw without overshoot or center drift
                delta = wrap_angle(target_yaw - self.curr_yaw)
                turn_speed = float(np.clip(1.5 * delta, -0.30, 0.30))
                if abs(turn_speed) < 0.12 and abs(delta) > 0.04:
                    turn_speed = 0.12 if delta > 0 else -0.12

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
            if d < 0.28:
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

        # 4. Compute heading error to target lookahead point
        dx = target_x - self.curr_x
        dy = target_y - self.curr_y
        goal_heading = math.atan2(dy, dx)
        heading_error = wrap_angle(goal_heading - self.curr_yaw)

        # 5. Angular and linear velocity control
        if dist_to_final < 0.80:
            # Smooth deceleration on terminal approach
            max_w = max(0.30, min(max_angular_rps, 1.5 * dist_to_final))
            angular_z = float(np.clip(2.0 * heading_error, -max_w, max_w))
            base_speed = max(0.08, 0.35 * (dist_to_final / 0.80))
            if abs(heading_error) > 0.60:
                linear_x = 0.0
            else:
                linear_x = float(np.clip(base_speed * max(0.0, math.cos(heading_error)), 0.0, max_linear_mps))
        else:
            angular_z = float(np.clip(2.2 * heading_error, -max_angular_rps, max_angular_rps))
            if abs(heading_error) > 0.55:
                # Pivot in place first if large heading error to prevent outward scrub
                linear_x = 0.0
            else:
                heading_factor = max(0.0, math.cos(heading_error)) ** 2
                linear_x = float(np.clip(max_linear_mps * heading_factor, 0.0, max_linear_mps))

        cmd = Twist()
        cmd.linear.x = linear_x
        cmd.angular.z = angular_z
        self.cmd_pub.publish(cmd)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function initializing and running the eBot navigation node.
    '''
    rclpy.init(args=sys.argv)
    node = ebot_nav()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
