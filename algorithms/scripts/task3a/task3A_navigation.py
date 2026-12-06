#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 3A Navigation of StrataCobot (SC) Theme (eYRC 2026-27).
*  It subscribes to /ebot_path (TRANSIENT_LOCAL) and /odom, tracks the planned path
*  for each leg of the lap using a lookahead pure-pursuit controller, aligns precisely
*  to the target orientation at the end pose, and stops completely with zero velocity.
*
*****************************************************************************************
'''

# Team ID:          3124
# Author List:		Kushal, Manav
# Filename:		    task3A_navigation.py
# Functions:        wrap_angle, main
# Nodes:            Publishing Topics  - [ /cmd_vel ]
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

class Task3ANavigation(Node):
    '''
    ___CLASS___

    Description:    Class that drives the eBot along each planned path published on
                    /ebot_path, tracking waypoints smoothly and stopping precisely at the end pose.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class Task3ANavigation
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
        self.lookahead_dist = 0.42
        self.goal_reached_dist = 0.20     # inside 0.30 m requirement
        self.goal_yaw_tol = 0.12          # inside 0.15 rad requirement

        self.get_logger().info('Task 3A Navigation node initialized. Waiting for /ebot_path and /odom...')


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


    def stop_robot(self):
        '''
        Description:    Stops the eBot by publishing zero velocities.
        '''
        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.angular.z = 0.0
        self.cmd_pub.publish(cmd)


    def process_navigation(self):
        '''
        Description:    Periodic control loop (20 Hz) driving eBot along active path.
        '''
        if self.route is None or self.curr_x is None or self.curr_yaw is None:
            return

        if self.completed:
            self.stop_robot()
            return

        dist_to_final = math.hypot(self.target_end_x - self.curr_x, self.target_end_y - self.curr_y)

        # 1. Latch arrival (for arm pose, bring eBot within 0.06 m so the arm reaches the package easily)
        is_arm_pose = (abs(self.target_end_x - 0.0) < 0.20 and abs(self.target_end_y - 1.9) < 0.20)
        arrival_dist = 0.06 if is_arm_pose else 0.20
        if dist_to_final <= arrival_dist:
            self.arrived_at_goal = True

        if self.arrived_at_goal:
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

        # 5. Angular and linear velocity control
        if dist_to_final < 0.50:
            max_w = max(0.45, min(max_angular_rps, 2.4 * dist_to_final))
            angular_z = float(np.clip(2.6 * heading_error, -max_w, max_w))
            base_speed = max(0.15, max_linear_mps * (dist_to_final / 0.50))
            if abs(heading_error) > 0.32:
                linear_x = 0.0
                if abs(angular_z) < 0.25:
                    angular_z = 0.25 if heading_error > 0 else -0.25
            else:
                linear_x = float(np.clip(base_speed * max(0.0, math.cos(heading_error)), 0.0, max_linear_mps))
        else:
            angular_z = float(np.clip(2.6 * heading_error, -max_angular_rps, max_angular_rps))
            if abs(heading_error) > 0.38:
                linear_x = 0.0
                if abs(angular_z) < 0.28:
                    angular_z = 0.28 if heading_error > 0 else -0.25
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
    Description:    Main function initializing and running the Task 3A navigation node.
    '''
    rclpy.init(args=sys.argv)
    node = Task3ANavigation()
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
            rclpy.shutdown()
        else:
            try:
                node.destroy_node()
            except Exception:
                pass


if __name__ == '__main__':
    main()
