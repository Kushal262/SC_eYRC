#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 2A Manipulation of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          3124
# Author List:      Kushal, Manav
# Filename:         task2A_manipulation.py
# Functions:
#                   main
# Nodes:            Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status, /ur7e/end_effector/force_magnitude, /detected_ores ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import json
import tf2_ros
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, Float32, String
from std_srvs.srv import SetBool, Trigger
from rclpy.time import Time


##################### TASK CONSTANTS #######################

# Servo namespace and controller names
servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'

# Base coordinate frame for Cartesian command publication
base_frame = 'base_link'

# Controlled arm joint names in UR chain order
joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# Mid-range joint angles to unfold out of folded start pose
unfold_target = [0.0, -1.20, -1.60, -1.90, 1.57, 1.57]

# Safe transit height and via pose to clear all base obstacles (matches Task 1B Waypoint 2)
z_travel = 0.38
via_pose = (-0.75, 0.0, z_travel)

# Cargo rover corridor entry pose (above Azurite container along the rover rail)
rover_corridor_entry = (-0.7430, 0.5280, z_travel)

# Container drop positions on the cargo rover in base_link (x, y, z)
# Azurite (farthest), Malachite (middle), Vanadinite (nearest)
z_drop = 0.28
container_poses = {
    'azurite_ore':    (-0.7430, 0.5280, z_drop),
    'malachite_ore':  (-0.4097, 0.5280, z_drop),
    'vanadinite_ore': (-0.0763, 0.5280, z_drop),
}

# Velocity safety limits enforced by ur_arm_controller
cap_linear_mps = 0.15
cap_angular_rps = 0.35
cap_joint_rps = 0.35


##################### CLASS DEFINITION #######################

class Task2AManipulation(Node):
    '''
    ___CLASS___

    Description:    Node that controls the UR7e robotic arm to pick detected ores
                    from the conveyor using the magnetic tool and sort them into
                    their corresponding containers on the cargo rover.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class Task2AManipulation
        '''

        super().__init__(
            'task2a_manipulation_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)
        self.force_sub = self.create_subscription(
            Float32, '/ur7e/end_effector/force_magnitude', self.forcecb, 20)
        self.ores_sub = self.create_subscription(String, '/detected_ores', self.orescb, 10)

        ############ Service CLIENTS ############

        self.switch_cli = self.create_client(SwitchController, f'{servo_ns}/switch_controller')
        self.unlock_cli = self.create_client(Trigger, f'{servo_ns}/unlock_protective_stop')
        self.magnet_cli = self.create_client(SetBool, '/magnet')

        ############ Constructor VARIABLES/OBJECTS ############

        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        control_rate = 0.05     # 20 Hz rate
        self.timer = self.create_timer(control_rate, self.process_control)

        self.tcp_pose = None
        self.tcp_quat = None
        self.joint_angles = None
        self.arm_status = None
        self.force_magnitude = 0.0
        self.last_status = None

        self.state = 'WAIT_FOR_DATA'
        self.switch_future = None
        self.service_future = None
        self.state_start_time = None

        # Control gains, limits, and thresholds
        self.cruise_speed = 0.11
        self.kp_linear = 1.8
        self.kp_angular = 0.5
        self.target_tolerance = 0.020
        self.blend_radius = 0.07
        self.unfold_tolerance = 0.05
        self.z_hover = 0.06
        self.last_cmd_vel = [0.0, 0.0, 0.0]

        # Ore handling records and queue
        self.discovered_ores = {}
        self.ore_queue = []
        self.current_ore = None
        self.current_target = None
        self.settle_duration = 1.2


    def tcpposecb(self, data):
        '''
        Description:    Callback function for the tool pose topic.

        Args:
            data        (PoseStamped): Tool pose in base_link

        Returns:
        '''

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


    def jointstatecb(self, data):
        '''
        Description:    Callback function for joint states.

        Args:
            data        (JointState): Joint positions and velocities

        Returns:
        '''

        angles = []
        for name in joint_names:
            if name in data.name:
                idx = data.name.index(name)
                angles.append(data.position[idx])
            else:
                angles.append(0.0)
        self.joint_angles = angles


    def armstatuscb(self, data):
        '''
        Description:    Callback function for arm status code.

        Args:
            data        (Int32): Arm state code

        Returns:
        '''

        self.arm_status = data.data
        if self.arm_status != self.last_status:
            self.last_status = self.arm_status
            self.get_logger().info(f'Arm status updated: {self.arm_status}')


    def forcecb(self, data):
        '''
        Description:    Callback function for wrist force magnitude.

        Args:
            data        (Float32): Measured force at tool in Newtons

        Returns:
        '''

        self.force_magnitude = data.data


    def orescb(self, data):
        '''
        Description:    Callback function receiving detected ores from perception.

        Args:
            data        (String): JSON-encoded list of detected ore objects

        Returns:
        '''

        try:
            ore_list = json.loads(data.data)
            for ore in ore_list:
                name = ore['name']
                if name not in self.discovered_ores:
                    self.discovered_ores[name] = ore
                    self.get_logger().info(
                        f"Perception discovered {name} at ({ore['x']:.3f}, {ore['y']:.3f}, {ore['z']:.3f})")
        except Exception as e:
            self.get_logger().warn(f'Failed to parse /detected_ores: {e}')


    def switch_controller(self, activate, deactivate):
        '''
        Description:    Switches the active input controller on ur_arm_controller.

        Args:
            activate    (str): Controller to activate
            deactivate  (str): Controller to deactivate

        Returns:
            future      (Future): Async future
        '''

        if not self.switch_cli.service_is_ready():
            return None
        req = SwitchController.Request()
        req.activate_controllers = [activate]
        req.deactivate_controllers = [deactivate]
        req.strictness = SwitchController.Request.STRICT
        self.switch_future = self.switch_cli.call_async(req)
        return self.switch_future


    def set_magnet(self, state):
        '''
        Description:    Energizes or de-energizes the electromagnet tool.

        Args:
            state       (bool): True to turn on, False to turn off

        Returns:
            future      (Future): Async future
        '''

        if not self.magnet_cli.service_is_ready():
            return None
        req = SetBool.Request()
        req.data = state
        self.service_future = self.magnet_cli.call_async(req)
        return self.service_future


    def publish_zero_twist(self):
        '''
        Description:    Publishes zero twist to hold the arm stationary.

        Args:
        Returns:
        '''

        self.last_cmd_vel = [0.0, 0.0, 0.0]
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = base_frame
        self.twist_pub.publish(cmd)


    def publish_zero_joint(self):
        '''
        Description:    Publishes zero joint velocities.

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
        Description:    Computes angular velocity to align tool Z-axis with target direction.

        Args:
            target_axis (tuple): Target direction vector (x, y, z)

        Returns:
            tuple: (wx, wy, wz) angular velocity components
        '''

        if self.tcp_quat is None:
            return 0.0, 0.0, 0.0

        qx, qy, qz, qw = self.tcp_quat

        ax = 2.0 * (qx * qz + qw * qy)
        ay = 2.0 * (qy * qz - qw * qx)
        az = 1.0 - 2.0 * (qx * qx + qy * qy)

        bx, by, bz = target_axis
        blen = math.sqrt(bx * bx + by * by + bz * bz)
        if blen < 1e-9:
            return 0.0, 0.0, 0.0
        bx, by, bz = bx / blen, by / blen, bz / blen

        cx = ay * bz - az * by
        cy = az * bx - ax * bz
        cz = ax * by - ay * bx
        c_mag = math.sqrt(cx * cx + cy * cy + cz * cz)
        dot_ab = ax * bx + ay * by + az * bz

        if c_mag < 1e-9:
            return 0.0, 0.0, 0.0

        angle = math.atan2(c_mag, dot_ab)

        wx = self.kp_angular * (cx / c_mag) * angle
        wy = self.kp_angular * (cy / c_mag) * angle
        wz = self.kp_angular * (cz / c_mag) * angle

        omag = math.sqrt(wx * wx + wy * wy + wz * wz)
        cap = 0.25
        if omag > cap:
            scale = cap / omag
            wx *= scale
            wy *= scale
            wz *= scale

        return wx, wy, wz


    def process_control(self):
        '''
        Description:    Main control loop running at 20 Hz implementing the
                        manipulation state machine.

        Args:
        Returns:
        '''

        if self.tcp_pose is None or self.joint_angles is None or self.arm_status is None:
            return

        # Recover from critical latch if triggered
        if self.arm_status >= 20:
            if self.unlock_cli.service_is_ready():
                self.unlock_cli.call_async(Trigger.Request())
                self.get_logger().warn(f'Critical stop {self.arm_status} detected. Requesting unlock...')
            self.send_twist(0.0, 0.0, 0.03)
            return

        # ========================
        # STATE: WAIT_FOR_DATA
        # ========================
        if self.state == 'WAIT_FOR_DATA':
            self.get_logger().info('Telemetry received. Switching to joint controller for unfolding...')
            self.state = 'SWITCH_TO_JOINT'
            return

        # ========================
        # STATE: SWITCH_TO_JOINT
        # ========================
        elif self.state == 'SWITCH_TO_JOINT':
            if self.switch_future is None:
                future = self.switch_controller(joint_controller, twist_controller)
                if future is None:
                    return
            elif self.switch_future.done():
                self.get_logger().info('Joint controller active. Unfolding arm...')
                self.state = 'UNFOLDING'
                self.switch_future = None
            self.publish_zero_twist()
            return

        # ========================
        # STATE: UNFOLDING
        # ========================
        elif self.state == 'UNFOLDING':
            all_close = True
            velocities = []
            for i in range(6):
                error = unfold_target[i] - self.joint_angles[i]
                if abs(error) > self.unfold_tolerance:
                    all_close = False
                # Fast proportional unfolding, clamped to 0.32 rad/s (under 0.35 cap)
                vel = max(-0.32, min(0.32, 1.5 * error))
                velocities.append(vel)

            if all_close:
                self.publish_zero_joint()
                self.get_logger().info('Arm unfolded. Switching to twist controller...')
                self.switch_future = None
                self.state = 'SWITCH_TO_TWIST'
                return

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
                self.get_logger().info('Twist controller active. Waiting for ore detection...')
                self.state = 'WAIT_FOR_ORES'
                self.state_start_time = self.get_clock().now()
                self.switch_future = None
            self.publish_zero_joint()
            return

        # ========================
        # STATE: WAIT_FOR_ORES
        # ========================
        elif self.state == 'WAIT_FOR_ORES':
            self.publish_zero_twist()
            elapsed = (self.get_clock().now() - self.state_start_time).nanoseconds / 1e9

            # Build queue once 4 ores are discovered or after buffer timeout
            if len(self.discovered_ores) >= 4 or (len(self.discovered_ores) > 0 and elapsed > 5.0):
                # Sort discovered ores by X coordinate descending to pick nearest first
                sorted_ores = sorted(
                    self.discovered_ores.values(),
                    key=lambda o: o['x'],
                    reverse=True
                )
                self.ore_queue = list(sorted_ores)
                self.get_logger().info(f'Ore queue built: {[o["name"] for o in self.ore_queue]}')
                self.select_next_ore()
            return

        # ========================
        # STATE: APPROACH_HIGH
        # ========================
        elif self.state == 'APPROACH_HIGH':
            tx, ty, tz = self.current_target
            cx, cy, cz = self.tcp_pose
            dx, dy, dz = tx - cx, ty - cy, tz - cz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            # Blend smoothly into hover descent without coming to a stop
            if dist <= self.blend_radius:
                self.current_target = (self.current_ore['x'], self.current_ore['y'], self.z_hover)
                self.state = 'APPROACH_HOVER'
                self.get_logger().info(
                    f'Blending into hover descent over {self.current_ore["name"]}...')
                return

            speed = min(self.cruise_speed, self.kp_linear * dist)
            self.send_twist(dx / dist * speed, dy / dist * speed, dz / dist * speed)
            return

        # ========================
        # STATE: APPROACH_HOVER
        # ========================
        elif self.state == 'APPROACH_HOVER':
            tx, ty, tz = self.current_target
            cx, cy, cz = self.tcp_pose
            dx, dy, dz = tx - cx, ty - cy, tz - cz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            if dist <= self.target_tolerance:
                self.publish_zero_twist()
                self.state = 'ENERGIZE_MAGNET'
                self.service_future = None
                self.get_logger().info(f'Reached hover over {self.current_ore["name"]}. Energizing magnet...')
                return

            speed = min(self.cruise_speed, self.kp_linear * dist)
            self.send_twist(dx / dist * speed, dy / dist * speed, dz / dist * speed)
            return

        # ========================
        # STATE: ENERGIZE_MAGNET
        # ========================
        elif self.state == 'ENERGIZE_MAGNET':
            self.publish_zero_twist()
            if self.service_future is None:
                self.set_magnet(True)
            elif self.service_future.done():
                self.service_future = None
                self.state = 'DESCEND_TO_ORE'
                self.get_logger().info(f'Magnet ON. Descending towards {self.current_ore["name"]}...')
            return

        # ========================
        # STATE: DESCEND_TO_ORE
        # ========================
        elif self.state == 'DESCEND_TO_ORE':
            cx, cy, cz = self.tcp_pose
            ore_z = self.current_ore['z']

            # Stop descent if tool presses onto ore face or reaches contact depth
            contact = (self.force_magnitude > 0.8) or (cz <= ore_z + 0.003) or (self.arm_status == 12)

            if contact:
                self.state = 'LIFT_ORE'
                self.state_start_time = self.get_clock().now()
                self.get_logger().info(
                    f'Contact detected (force: {self.force_magnitude:.2f} N, z: {cz:.3f}). Lifting ore...')
                return

            # Keep x, y centered above ore while descending smoothly
            dx = self.current_ore['x'] - cx
            dy = self.current_ore['y'] - cy
            vx = max(-0.02, min(0.02, self.kp_linear * dx))
            vy = max(-0.02, min(0.02, self.kp_linear * dy))
            z_err = ore_z - cz
            vz = max(-0.035, min(-0.012, 1.2 * z_err))

            self.send_twist(vx, vy, vz)
            return

        # ========================
        # STATE: LIFT_ORE
        # ========================
        elif self.state == 'LIFT_ORE':
            cx, cy, cz = self.tcp_pose
            if cz >= z_travel - 0.02:
                self.state = 'MOVE_VIA_ROVER'
                self.current_target = via_pose
                self.get_logger().info(f'Ore lifted (force: {self.force_magnitude:.2f} N). Moving to via pose...')
                return

            self.send_twist(0.0, 0.0, 0.06)
            return

        # ========================
        # STATE: MOVE_VIA_ROVER
        # ========================
        elif self.state == 'MOVE_VIA_ROVER':
            tx, ty, tz = self.current_target
            cx, cy, cz = self.tcp_pose
            dx, dy, dz = tx - cx, ty - cy, tz - cz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            # Blend smoothly into the cargo rover corridor without stopping
            if dist <= self.blend_radius:
                self.state = 'MOVE_TO_CORRIDOR'
                self.current_target = rover_corridor_entry
                self.get_logger().info('Blending past via-pose toward rover corridor entry...')
                return

            speed = min(self.cruise_speed, self.kp_linear * dist)
            self.send_twist(dx / dist * speed, dy / dist * speed, dz / dist * speed)
            return

        # ========================
        # STATE: MOVE_TO_CORRIDOR
        # ========================
        elif self.state == 'MOVE_TO_CORRIDOR':
            tx, ty, tz = self.current_target
            cx, cy, cz = self.tcp_pose
            dx, dy, dz = tx - cx, ty - cy, tz - cz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            # Once entering the corridor (Y=0.5280), route along the rail to the container X
            if dist <= self.blend_radius:
                ore_type = self.current_ore['type']
                target_container = container_poses[ore_type]
                self.current_target = (target_container[0], target_container[1], z_travel)
                self.state = 'MOVE_TO_CONTAINER_HIGH'
                self.get_logger().info(
                    f'Entered rover corridor. Gliding to {ore_type} container at X={target_container[0]:.3f}...')
                return

            speed = min(self.cruise_speed, self.kp_linear * dist)
            self.send_twist(dx / dist * speed, dy / dist * speed, dz / dist * speed)
            return

        # ========================
        # STATE: MOVE_TO_CONTAINER_HIGH
        # ========================
        elif self.state == 'MOVE_TO_CONTAINER_HIGH':
            tx, ty, tz = self.current_target
            cx, cy, cz = self.tcp_pose
            dx, dy, dz = tx - cx, ty - cy, tz - cz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            # Blend downward into the container opening
            if dist <= self.blend_radius:
                ore_type = self.current_ore['type']
                self.current_target = container_poses[ore_type]
                self.state = 'MOVE_TO_CONTAINER'
                self.get_logger().info(
                    f'Above container. Descending to place {self.current_ore["name"]} at Z={z_drop:.2f}...')
                return

            speed = min(self.cruise_speed, self.kp_linear * dist)
            self.send_twist(dx / dist * speed, dy / dist * speed, dz / dist * speed)
            return

        # ========================
        # STATE: MOVE_TO_CONTAINER
        # ========================
        elif self.state == 'MOVE_TO_CONTAINER':
            tx, ty, tz = self.current_target
            cx, cy, cz = self.tcp_pose
            dx, dy, dz = tx - cx, ty - cy, tz - cz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            if dist <= self.target_tolerance:
                self.publish_zero_twist()
                self.state = 'RELEASE_MAGNET'
                self.service_future = None
                self.get_logger().info(f'Arrived inside container. Releasing {self.current_ore["name"]}...')
                return

            speed = min(self.cruise_speed, self.kp_linear * dist)
            self.send_twist(dx / dist * speed, dy / dist * speed, dz / dist * speed)
            return

        # ========================
        # STATE: RELEASE_MAGNET
        # ========================
        elif self.state == 'RELEASE_MAGNET':
            self.publish_zero_twist()
            if self.service_future is None:
                self.set_magnet(False)
            elif self.service_future.done():
                self.service_future = None
                self.state = 'SETTLE_ORE'
                self.state_start_time = self.get_clock().now()
                self.get_logger().info('Magnet OFF. Letting ore settle in container...')
            return

        # ========================
        # STATE: SETTLE_ORE
        # ========================
        elif self.state == 'SETTLE_ORE':
            self.publish_zero_twist()
            elapsed = (self.get_clock().now() - self.state_start_time).nanoseconds / 1e9

            if elapsed >= self.settle_duration:
                self.get_logger().info(f'{self.current_ore["name"]} delivered successfully.')
                if self.ore_queue:
                    # Lift out of container before returning along corridor
                    cx, cy, cz = self.tcp_pose
                    self.current_target = (cx, cy, z_travel)
                    self.state = 'LIFT_FROM_CONTAINER'
                else:
                    self.state = 'ALL_DONE'
                    self.get_logger().info('*** ALL 4 ORES SORTED INTO CONTAINERS SUCCESSFULLY! ***')
            return

        # ========================
        # STATE: LIFT_FROM_CONTAINER
        # ========================
        elif self.state == 'LIFT_FROM_CONTAINER':
            cx, cy, cz = self.tcp_pose
            if cz >= z_travel - 0.02:
                self.current_target = rover_corridor_entry
                self.state = 'RETURN_TO_CORRIDOR'
                self.get_logger().info('Cleared container height. Returning via rover corridor...')
                return

            self.send_twist(0.0, 0.0, 0.06)
            return

        # ========================
        # STATE: RETURN_TO_CORRIDOR
        # ========================
        elif self.state == 'RETURN_TO_CORRIDOR':
            tx, ty, tz = self.current_target
            cx, cy, cz = self.tcp_pose
            dx, dy, dz = tx - cx, ty - cy, tz - cz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            # Blend back into clearance via-pose
            if dist <= self.blend_radius:
                self.current_target = via_pose
                self.state = 'MOVE_VIA_CONVEYOR'
                self.get_logger().info('Corridor cleared. Blending past via-pose to conveyor...')
                return

            speed = min(self.cruise_speed, self.kp_linear * dist)
            self.send_twist(dx / dist * speed, dy / dist * speed, dz / dist * speed)
            return

        # ========================
        # STATE: MOVE_VIA_CONVEYOR
        # ========================
        elif self.state == 'MOVE_VIA_CONVEYOR':
            tx, ty, tz = self.current_target
            cx, cy, cz = self.tcp_pose
            dx, dy, dz = tx - cx, ty - cy, tz - cz
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            # Blend directly into the next ore approach
            if dist <= self.blend_radius:
                self.select_next_ore()
                return

            speed = min(self.cruise_speed, self.kp_linear * dist)
            self.send_twist(dx / dist * speed, dy / dist * speed, dz / dist * speed)
            return

        # ========================
        # STATE: ALL_DONE
        # ========================
        elif self.state == 'ALL_DONE':
            self.publish_zero_twist()
            return


    def select_next_ore(self):
        '''
        Description:    Selects the next ore in the queue and prepares the approach hover.

        Args:
        Returns:
        '''

        if not self.ore_queue:
            self.state = 'ALL_DONE'
            return

        self.current_ore = self.ore_queue.pop(0)

        # Query latest transform from TF buffer if available
        ore_name = self.current_ore['name']
        try:
            tf_stamped = self.tf_buffer.lookup_transform(
                base_frame, ore_name, Time(), rclpy.duration.Duration(seconds=0.2))
            self.current_ore['x'] = tf_stamped.transform.translation.x
            self.current_ore['y'] = tf_stamped.transform.translation.y
            self.current_ore['z'] = tf_stamped.transform.translation.z
        except Exception:
            pass

        self.current_target = (self.current_ore['x'], self.current_ore['y'], z_travel)
        self.state = 'APPROACH_HIGH'
        self.get_logger().info(
            f'Targeting ore (high transit): {ore_name} ({self.current_ore["type"]}) at {self.current_target}')


    def send_twist(self, vx, vy, vz):
        '''
        Description:    Builds and publishes a velocity TwistStamped message
                        while regulating downward tool orientation and applying
                        acceleration smoothing.

        Args:
            vx          (float): Linear velocity X in base_link (m/s)
            vy          (float): Linear velocity Y in base_link (m/s)
            vz          (float): Linear velocity Z in base_link (m/s)

        Returns:
        '''

        # Clamp linear velocity magnitude to 0.12 m/s (under 0.15 cap)
        v_mag = math.sqrt(vx*vx + vy*vy + vz*vz)
        max_vel = 0.12
        if v_mag > max_vel:
            scale = max_vel / v_mag
            vx *= scale
            vy *= scale
            vz *= scale

        # Acceleration limiting for seamless velocity transitions
        # Max acceleration ~ 0.6 m/s^2. Control dt = 0.05 s => max step = 0.03 m/s
        max_step = 0.030
        dvx = vx - self.last_cmd_vel[0]
        dvy = vy - self.last_cmd_vel[1]
        dvz = vz - self.last_cmd_vel[2]
        d_mag = math.sqrt(dvx*dvx + dvy*dvy + dvz*dvz)
        if d_mag > max_step:
            scale_a = max_step / d_mag
            vx = self.last_cmd_vel[0] + dvx * scale_a
            vy = self.last_cmd_vel[1] + dvy * scale_a
            vz = self.last_cmd_vel[2] + dvz * scale_a

        self.last_cmd_vel = [vx, vy, vz]

        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = base_frame
        cmd.twist.linear.x = vx
        cmd.twist.linear.y = vy
        cmd.twist.linear.z = vz

        # Orient tool straight down (0, 0, -1) in base_link
        wx, wy, wz = self.compute_orientation_velocity((0.0, 0.0, -1.0))
        cmd.twist.angular.x = wx
        cmd.twist.angular.y = wy
        cmd.twist.angular.z = wz

        self.twist_pub.publish(cmd)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function initializing the ROS 2 node and executor spin.
    '''

    rclpy.init(args=sys.argv)
    node = Task2AManipulation()
    node.get_logger().info('Task 2A Manipulation Node initialized.')

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass


if __name__ == '__main__':
    main()
