#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 1C of StrataCobot (SC) Theme (eYRC 2026-27).
*  It subscribes to /ebot_path (TRANSIENT_LOCAL), /odom, and /scan,
*  tracks all 10 waypoints in sequential order with strict <0.3 m tolerance (for bonus),
*  avoids rock obstacles using lidar perception and reactive avoidance, and stops on WP 10.
*
*****************************************************************************************
'''

# Team ID:          3124
# Author List:		Manav
# Filename:		    path_follower.py
# Functions:        wrap_angle, pathcb, odomcb, scancb, mapcb, process_navigation, main
# Nodes:		    Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /odom, /scan, /map ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import numpy as np
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


##################### TASK CONSTANTS #######################

path_topic = '/ebot_path'
odom_topic = '/odom'
scan_topic = '/scan'
cmd_topic = '/cmd_vel'
map_topic = '/map'

max_linear_mps = 0.5
max_angular_rps = 1.0

# Lidar forward offset relative to base_footprint (from URDF rplidar_joint origin x)
LIDAR_OFFSET_X = 0.2555

# Robot geometric safety radius (half-width ~0.25m, half-length ~0.31m)
ROBOT_CLEARANCE_RADIUS = 0.40  # meters


def wrap_angle(angle):
    '''
    Normalizes angle to [-pi, pi]
    '''
    return math.atan2(math.sin(angle), math.cos(angle))


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    Description:    Class which serves the purpose to drive the eBot along the route
                    published on /ebot_path, through its waypoints, in order.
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
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)

        # Map subscription (also TRANSIENT_LOCAL)
        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, path_qos)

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
        self.map_data = None

        # Navigation state tracking
        self.current_wp_idx = 0
        self.total_wps = 0
        self.completed = False

        # Waypoint tolerances
        # Strict bonus threshold is 0.30 m. We aim for < 0.22 m to be well within bonus!
        self.wp_reached_threshold = 0.22
        # Final waypoint precision stop
        self.final_wp_threshold = 0.12

        self.get_logger().info('ebot_nav_node initialized. Waiting for /ebot_path, /odom, and /scan...')


    def pathcb(self, data):
        '''
        Description:    Callback function for the route topic.
                        Stores waypoints once and logs arrival.
        '''
        if self.route is not None:
            return  # Take the route only once

        self.route = data
        self.route_points = []
        for i, pose_stamped in enumerate(data.poses):
            pos = pose_stamped.pose.position
            self.route_points.append((pos.x, pos.y))

        self.total_wps = len(self.route_points)
        frame = data.header.frame_id
        self.get_logger().info(
            f'Received route on {path_topic}: {self.total_wps} waypoints in frame "{frame}".'
        )
        for i, (wx, wy) in enumerate(self.route_points):
            self.get_logger().info(f'  WP {i+1}: ({wx:.3f}, {wy:.3f})')


    def odomcb(self, data):
        '''
        Description:    Callback function for odometry.
                        Extracts position (x, y) and yaw.
        '''
        self.odom = data
        pos = data.pose.pose.position
        self.curr_x = pos.x
        self.curr_y = pos.y

        q = data.pose.pose.orientation
        # yaw = atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.curr_yaw = math.atan2(siny_cosp, cosy_cosp)


    def scancb(self, data):
        '''
        Description:    Callback function for lidar LaserScan.
        '''
        self.scan = data


    def mapcb(self, data):
        '''
        Description:    Callback function for OccupancyGrid map.
        '''
        self.map_data = data


    def process_navigation(self):
        '''
        Description:    Periodic control loop (20 Hz) driving eBot through waypoints.
        '''
        # Return early until route, odometry and scan have all arrived
        if self.route is None or self.curr_x is None or self.curr_yaw is None or self.scan is None:
            return

        if self.completed:
            self.stop_robot()
            return

        # Target waypoint coordinates
        target_x, target_y = self.route_points[self.current_wp_idx]
        dist_to_wp = math.hypot(target_x - self.curr_x, target_y - self.curr_y)

        is_last_wp = (self.current_wp_idx == self.total_wps - 1)
        active_threshold = self.final_wp_threshold if is_last_wp else self.wp_reached_threshold

        # Check if current waypoint is reached
        if dist_to_wp <= active_threshold:
            self.get_logger().info(
                f'*** Waypoint {self.current_wp_idx + 1}/{self.total_wps} REACHED at distance {dist_to_wp:.3f} m! ***'
            )
            if is_last_wp:
                self.completed = True
                self.get_logger().info('Completed all 10 waypoints! Stopping eBot.')
                self.stop_robot()
                return
            else:
                self.current_wp_idx += 1
                target_x, target_y = self.route_points[self.current_wp_idx]
                dist_to_wp = math.hypot(target_x - self.curr_x, target_y - self.curr_y)

        # ----------------- Obstacle Perception from LaserScan -----------------
        # The lidar sweeps +/- 90 deg (angle_min to angle_max)
        angle_min = self.scan.angle_min
        angle_inc = self.scan.angle_increment
        r_min = max(0.20, self.scan.range_min)
        r_max = min(4.0, self.scan.range_max)

        # Transform valid points to robot base frame
        # x_base = LIDAR_OFFSET_X + r * cos(theta_lidar)
        # y_base = r * sin(theta_lidar)
        obs_points_base = []
        for i, r in enumerate(self.scan.ranges):
            if math.isfinite(r) and (r_min <= r <= r_max):
                beam_angle = angle_min + i * angle_inc
                xb = LIDAR_OFFSET_X + r * math.cos(beam_angle)
                yb = r * math.sin(beam_angle)
                obs_points_base.append((xb, yb, r))

        # Check forward safety corridor
        repulse_y = 0.0
        min_forward_dist = float('inf')
        forward_corridor_width = 0.48  # corridor around heading
        warning_dist = 1.20           # start steering when obstacle within 1.2 m

        for xb, yb, r in obs_points_base:
            if 0.05 < xb < warning_dist and abs(yb) < forward_corridor_width:
                if xb < min_forward_dist:
                    min_forward_dist = xb
                # Repulsive force perpendicular to robot motion
                weight = (warning_dist - xb) / (abs(yb) + 0.12)
                if yb >= 0:
                    repulse_y -= weight
                else:
                    repulse_y += weight

        # ----------------- Guidance & Pure Pursuit / Heading -----------------
        dx = target_x - self.curr_x
        dy = target_y - self.curr_y
        goal_heading_world = math.atan2(dy, dx)
        heading_to_goal = wrap_angle(goal_heading_world - self.curr_yaw)

        effective_heading_error = heading_to_goal
        # Add obstacle avoidance deflection if obstacle detected and not right on top of waypoint
        if min_forward_dist < warning_dist and dist_to_wp > 0.40:
            avoid_bias = np.clip(repulse_y * 0.14, -0.85, 0.85)
            effective_heading_error = wrap_angle(heading_to_goal + avoid_bias)

        # ----------------- Skid-Steer Controller -----------------
        Kp_w = 2.0
        angular_z = Kp_w * effective_heading_error
        angular_z = float(np.clip(angular_z, -max_angular_rps, max_angular_rps))

        heading_factor = max(0.0, math.cos(effective_heading_error))
        
        # If heading error is large (> 60 deg), spin on spot
        if abs(effective_heading_error) > 1.05:
            linear_x = 0.0
        else:
            base_speed = max_linear_mps * heading_factor
            if is_last_wp and dist_to_wp < 0.6:
                base_speed = min(base_speed, max(0.12, 0.4 * dist_to_wp))
            if min_forward_dist < 0.65:
                base_speed = min(base_speed, 0.15)
            linear_x = float(np.clip(base_speed, 0.0, max_linear_mps))

        # Publish Twist
        cmd = Twist()
        cmd.linear.x = linear_x
        cmd.angular.z = angular_z
        self.cmd_pub.publish(cmd)


    def stop_robot(self):
        '''
        Description:    Stops the eBot by publishing zero velocities.
        '''
        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.angular.z = 0.0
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
        rclpy.shutdown()


if __name__ == '__main__':
    main()
