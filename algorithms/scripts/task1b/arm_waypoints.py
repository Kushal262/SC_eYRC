#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 1B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ SC#3124 ]
# Author List:		[ Kuhal,Manav]
# Filename:		    arm_waypoints.py
# Functions:
#			        main
# Nodes:		    Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32


##################### TASK CONSTANTS #######################

# Tool positions in base_link, in metres, in the order they must be reached. The tool
# stops at each one and holds it for at least two seconds. Copy the signs as they are:
# base_link is the UR7e's own frame, not the Gazebo world's.
waypoints = [
    (-0.4085, -0.5379, 0.1967),   # 1
    (-0.8000, -0.0005, 0.3967),   # 2
    (-0.7430,  0.5280, 0.1967),   # 3
    (-0.4097,  0.5280, 0.1967),   # 4
    (-0.0763,  0.5280, 0.1967),   # 5
]

path = [
    {'pos': waypoints[0], 'scoring': True,  'wp': 1},
    {'pos': waypoints[1], 'scoring': True,  'wp': 2},
    {'pos': waypoints[2], 'scoring': True,  'wp': 3},
    {'pos': waypoints[3], 'scoring': True,  'wp': 4},
    {'pos': waypoints[4], 'scoring': True,  'wp': 5},
]

# The two command interfaces. Only ONE is active at a time; messages to the other are
# accepted and ignored.
servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'

# The only frame a twist may be stamped with; any other is refused, not converted.
base_frame = 'base_link'

# JointJog velocities are matched to these names, in this order.
joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# What the servo accepts. A command above one of these is dropped WHOLE, not clamped.
cap_linear_mps = 0.15     # magnitude of a twist's linear part
cap_angular_rps = 0.35    # magnitude of its angular part
cap_joint_rps = 0.35      # per joint

# Dead-man switch: the arm stops this long after the last message it received.
command_timeout_s = 0.15

# Mid-range joint angles: away from elbow limit and wrist singularity.
# See "Joint limits and the start pose" in the UR7e manual.
unfold_target = [0.0, -1.20, -1.60, -1.90, 1.57, 1.57]


##################### CLASS DEFINITION #######################

class arm_waypoints(Node):
    '''
    ___CLASS___

    Description:    Class which drives the UR7e's tool through the given waypoints using
                    the arm's velocity command interfaces.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class arm_waypoints
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(                                                               # registering node
            'arm_waypoints_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)    # end-effector velocity, in base_link
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)        # per-joint velocity

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05                                                             # rate of time to run one control cycle (seconds)
        self.switch_cli = self.create_client(                                           # client used to pick which command topic is live
            SwitchController, f'{servo_ns}/switch_controller')
        self.timer = self.create_timer(control_rate, self.process_waypoints)            # creating a timer based function which gets called on every 0.05 seconds (as defined by 'control_rate' variable)

        self.tcp_pose = None                                                            # tool pose variable (from tcpposecb())
        self.tcp_quat = None                                                            # tool orientation quaternion (from tcpposecb())
        self.joint_angles = None                                                        # joint feedback variable (from jointstatecb())
        self.arm_status = None                                                          # arm state code variable (from armstatuscb())

        ############ ADD YOUR CODE HERE ############

        # State machine for the control loop
        self.state = 'WAIT_FOR_DATA'            # WAIT_FOR_DATA -> SWITCH_TO_JOINT -> UNFOLDING -> SWITCH_TO_TWIST -> MOVING -> HOLDING -> FINISHED
        self.current_path_idx = 0               # index into the path list
        self.hold_start_time = None             # timestamp when hold began
        self.switch_future = None               # async future for controller switch
        self.last_status = None                 # for logging status changes only

        # Control parameters
        self.cruise_speed = 0.10                # m/s, safely under 0.15 cap
        self.kp_linear = 1.5                    # proportional gain for approach speed
        self.kp_angular = 0.5                   # proportional gain for orientation
        self.scoring_tolerance = 0.020          # 20 mm, inside 30 mm bonus threshold
        self.via_tolerance = 0.060              # 60 mm, fly-through for via-points
        self.hold_duration = 2.3                # seconds, above the required 2.0 s
        self.unfold_tolerance = 0.05            # rad, joint tolerance for unfolding

        ############################################


    def tcpposecb(self, data):
        '''
        Description:    Callback function for the tool pose topic.
                        Use this function to receive where the tool currently is.

        Args:
            data (PoseStamped):    Pose of the tool, reported in base_link

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        self.tcp_pose = (
            data.pose.position.x,
            data.pose.position.y,
            data.pose.position.z,
        )
        self.tcp_quat = (
            data.pose.orientation.x,
            data.pose.orientation.y,
            data.pose.orientation.z,
            data.pose.orientation.w,
        )

        ############################################


    def jointstatecb(self, data):
        '''
        Description:    Callback function for the joint states topic.
                        Use this function to receive the current angle of each joint.

        Args:
            data (JointState):    Joint feedback published by the arm

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # Match by name — the order is not promised
        angles = []
        for name in joint_names:
            if name in data.name:
                idx = data.name.index(name)
                angles.append(data.position[idx])
            else:
                angles.append(0.0)
        self.joint_angles = angles

        ############################################


    def armstatuscb(self, data):
        '''
        Description:    Callback function for the arm status topic.
                        Use this function to receive the arm's current state code.

        Args:
            data (Int32):    One state code describing what the arm is doing

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        self.arm_status = data.data
        # Log only on changes
        if self.arm_status != self.last_status:
            self.last_status = self.arm_status
            self.get_logger().info(f'Arm status: {self.arm_status}')

        ############################################


    def switch_controller(self, activate, deactivate):
        '''
        Description:    Function to make one of the arm's two command interfaces the active
                        one, so that commands published to it are acted on.

        Args:
            activate    (str):      Name of the controller to activate
            deactivate  (str):      Name of the controller to deactivate

        Returns:
            future      (Future):   The async future, or None if service is not ready
        '''

        ############ ADD YOUR CODE HERE ############

        if not self.switch_cli.service_is_ready():
            return None
        req = SwitchController.Request()
        req.activate_controllers = [activate]
        req.deactivate_controllers = [deactivate]
        req.strictness = SwitchController.Request.STRICT
        self.switch_future = self.switch_cli.call_async(req)
        return self.switch_future

        ############################################


    def publish_zero_twist(self):
        '''
        Description:    Publishes a zero-velocity twist to keep the arm stationary.
                        Must be called every tick during holds and transitions so
                        the dead-man switch does not trip.

        Args:
        Returns:
        '''

        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = base_frame
        self.twist_pub.publish(cmd)


    def publish_zero_joint(self):
        '''
        Description:    Publishes zero velocities on the joint interface.

        Args:
        Returns:
        '''

        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = joint_names
        msg.velocities = [0.0] * 6
        self.joint_pub.publish(msg)


    def compute_orientation_velocity(self, target_axis):
        '''
        Description:    Computes angular velocity to align the tool's Z-axis toward a
                        desired direction using axis-angle control.
                        Uses:  c = cross(a, b),  e = c/|c| * atan2(|c|, dot(a,b)),
                               omega = Kp * e

        Args:
            target_axis     (tuple):    Desired direction for the tool Z-axis (x, y, z)

        Returns:
            wx              (float):    Angular velocity about X in rad/s
            wy              (float):    Angular velocity about Y in rad/s
            wz              (float):    Angular velocity about Z in rad/s
        '''

        if self.tcp_quat is None:
            return 0.0, 0.0, 0.0

        qx, qy, qz, qw = self.tcp_quat

        # Current tool Z-axis = third column of the rotation matrix from quaternion
        ax = 2.0 * (qx * qz + qw * qy)
        ay = 2.0 * (qy * qz - qw * qx)
        az = 1.0 - 2.0 * (qx * qx + qy * qy)

        # Normalize target direction
        bx, by, bz = target_axis
        blen = math.sqrt(bx * bx + by * by + bz * bz)
        if blen < 1e-9:
            return 0.0, 0.0, 0.0
        bx, by, bz = bx / blen, by / blen, bz / blen

        # c = cross(a, b)
        cx = ay * bz - az * by
        cy = az * bx - ax * bz
        cz = ax * by - ay * bx
        c_mag = math.sqrt(cx * cx + cy * cy + cz * cz)
        dot_ab = ax * bx + ay * by + az * bz

        if c_mag < 1e-9:
            return 0.0, 0.0, 0.0

        angle = math.atan2(c_mag, dot_ab)

        # omega = Kp * (axis * angle)
        wx = self.kp_angular * (cx / c_mag) * angle
        wy = self.kp_angular * (cy / c_mag) * angle
        wz = self.kp_angular * (cz / c_mag) * angle

        # Cap angular velocity at 0.25 rad/s (safely under the 0.35 cap)
        omag = math.sqrt(wx * wx + wy * wy + wz * wz)
        cap = 0.25
        if omag > cap:
            scale = cap / omag
            wx *= scale
            wy *= scale
            wz *= scale

        return wx, wy, wz


    def process_waypoints(self):
        '''
        Description:    Timer function used to drive the tool through the waypoints.
                        Runs at 20 Hz.  Implements a state machine:
                        1. Unfold joints (joint servoing) to escape the start pose
                        2. Navigate waypoints (end-effector servoing) using the approach loop

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # --- Gate: return until pose, joints and status have all arrived ---
        if self.tcp_pose is None or self.joint_angles is None or self.arm_status is None:
            return

        # --- If arm is critically latched (code >= 20), halt everything ---
        if self.arm_status >= 20:
            self.publish_zero_twist()
            return

        # ========================
        # STATE: WAIT_FOR_DATA
        # ========================
        if self.state == 'WAIT_FOR_DATA':
            self.get_logger().info('All topics received. Switching to joint controller for unfolding...')
            self.state = 'SWITCH_TO_JOINT'
            return

        # ========================
        # STATE: SWITCH_TO_JOINT
        # ========================
        elif self.state == 'SWITCH_TO_JOINT':
            # Initiate switch to joint controller
            if self.switch_future is None:
                future = self.switch_controller(joint_controller, twist_controller)
                if future is None:
                    return                      # service not ready yet, retry next tick
            elif self.switch_future.done():
                self.get_logger().info('Joint controller active. Unfolding arm to mid-range...')
                self.state = 'UNFOLDING'
                self.switch_future = None
            # Keep arm stable while waiting for the switch
            self.publish_zero_twist()
            return

        # ========================
        # STATE: UNFOLDING
        # ========================
        elif self.state == 'UNFOLDING':
            # Drive each joint proportionally toward the unfold target
            all_close = True
            velocities = []
            for i in range(6):
                error = unfold_target[i] - self.joint_angles[i]
                if abs(error) > self.unfold_tolerance:
                    all_close = False
                # Proportional control, clamped to 0.30 rad/s (under 0.35 cap)
                vel = max(-0.30, min(0.30, 0.8 * error))
                velocities.append(vel)

            if all_close:
                # Unfolding complete — stop joints and prepare to switch
                self.publish_zero_joint()
                self.get_logger().info('Arm unfolded. Switching to twist controller...')
                self.switch_future = None
                self.state = 'SWITCH_TO_TWIST'
                return

            # Publish joint velocities
            msg = JointJog()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.joint_names = joint_names
            msg.velocities = velocities
            self.joint_pub.publish(msg)
            return

        # ========================
        # STATE: SWITCH_TO_TWIST
        # ========================
        elif self.state == 'SWITCH_TO_TWIST':
            if self.switch_future is None:
                future = self.switch_controller(twist_controller, joint_controller)
                if future is None:
                    return
            elif self.switch_future.done():
                self.get_logger().info('Twist controller active. Beginning waypoint navigation.')
                self.state = 'MOVING'
                self.switch_future = None
            # Keep arm stable (joint controller still active during switch)
            self.publish_zero_joint()
            return

        # ========================
        # STATE: FINISHED
        # ========================
        elif self.state == 'FINISHED':
            self.publish_zero_twist()
            return

        # ========================
        # STATE: MOVING / HOLDING
        # ========================
        target_info = path[self.current_path_idx]
        tx, ty, tz = target_info['pos']
        is_scoring = target_info['scoring']
        wp_num = target_info['wp']

        cx, cy, cz = self.tcp_pose
        err_x = tx - cx
        err_y = ty - cy
        err_z = tz - cz
        distance = math.sqrt(err_x**2 + err_y**2 + err_z**2)

        # --- MOVING ---
        if self.state == 'MOVING':

            # Via-point: fly through without stopping
            if not is_scoring and distance <= self.via_tolerance:
                self.current_path_idx += 1
                nxt = path[self.current_path_idx]
                desc = f'Waypoint {nxt["wp"]}' if nxt['scoring'] else 'via-point'
                self.get_logger().info(f'Cleared via-point. Next: {desc} at {nxt["pos"]}')
                return

            # Scoring waypoint: transition to hold
            if is_scoring and distance <= self.scoring_tolerance:
                self.publish_zero_twist()
                self.state = 'HOLDING'
                self.hold_start_time = self.get_clock().now()
                self.get_logger().info(
                    f'Reached Waypoint {wp_num} (dist: {distance:.4f} m). '
                    f'Holding for {self.hold_duration} s...')
                return

            # --- Approach loop (from the manual) ---
            #   direction = error / distance           (unit vector toward target)
            #   speed     = min(cruise, Kp * distance) (cruise far away, slow near target)
            #   velocity  = direction * speed           (one vector, capped magnitude)
            direction_x = err_x / distance
            direction_y = err_y / distance
            direction_z = err_z / distance

            speed = min(self.cruise_speed, self.kp_linear * distance)

            vx = direction_x * speed
            vy = direction_y * speed
            vz = direction_z * speed

            # Build the twist command
            cmd = TwistStamped()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.header.frame_id = base_frame
            cmd.twist.linear.x = vx
            cmd.twist.linear.y = vy
            cmd.twist.linear.z = vz

            # Orientation: keep tool pointing downward (0, 0, -1) in base_link
            ang_x, ang_y, ang_z = self.compute_orientation_velocity((0.0, 0.0, -1.0))
            cmd.twist.angular.x = ang_x
            cmd.twist.angular.y = ang_y
            cmd.twist.angular.z = ang_z

            self.twist_pub.publish(cmd)

        # --- HOLDING ---
        elif self.state == 'HOLDING':
            # Publish zero twist every tick to maintain position
            self.publish_zero_twist()

            elapsed = (self.get_clock().now() - self.hold_start_time).nanoseconds / 1e9

            if elapsed >= self.hold_duration:
                self.get_logger().info(f'Waypoint {wp_num} hold complete ({elapsed:.1f} s).')
                self.current_path_idx += 1
                if self.current_path_idx >= len(path):
                    self.state = 'FINISHED'
                    self.get_logger().info('*** ALL 5 WAYPOINTS REACHED AND HELD! ***')
                else:
                    self.state = 'MOVING'
                    nxt = path[self.current_path_idx]
                    desc = f'Waypoint {nxt["wp"]}' if nxt['scoring'] else 'via-point'
                    self.get_logger().info(f'Navigating to {desc}: {nxt["pos"]}')

        ############################################


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    arm_waypoints class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('arm_waypoints_process')               # creating ROS node

    node.get_logger().info('Node created: Arm waypoints process')   # logging information

    arm_waypoints_class = arm_waypoints()                           # creating a new object for class 'arm_waypoints'

    rclpy.spin(arm_waypoints_class)                                 # spining on the object to make it alive in ROS 2 DDS

    arm_waypoints_class.destroy_node()                              # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()
