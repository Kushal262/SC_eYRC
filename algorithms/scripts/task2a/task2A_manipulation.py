#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 2A of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          3124
# Author List:		Kuhal, Manav
# Filename:		    task2A_manipulation.py
# Nodes:		    Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status,
#                                          /ur7e/end_effector/force_magnitude ]

import rclpy
import sys
import math
import traceback
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, Float32
from std_srvs.srv import SetBool, Trigger
import tf2_ros
from rclpy.time import Time


servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'
base_frame = 'base_link'

joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# Mid-range unfold target away from elbow limit and wrist singularity
unfold_target = [0.0, -1.20, -1.60, -1.90, 1.57, 1.57]

# Safe transit waypoint clearing central hopper structure comfortably
transit_waypoint = (-0.4500, 0.0000, 0.3800)

# Rest / Home position
home_pose = (-0.4085, -0.5379, 0.2500)

# Container compartment drop centers in base_link (x, y, z)
# 1st box (farthest, top): Vanadinite (orange)
# 2nd box (middle): Malachite (green)
# 3rd box (nearest, bottom): Azurite (blue)
container_drops = {
    'vanadinite': (-0.5800, 0.6400, 0.2000),
    'malachite':  (-0.3300, 0.6600, 0.2000),
    'azurite':    (-0.0280, 0.6600, 0.2000),
}

# Candidate ore frame names to scan in TF
CANDIDATE_ORE_NAMES = [
    'azurite_ore_1', 'azurite_ore_2', 'azurite_ore_3', 'azurite_ore_4',
    'malachite_ore_1', 'malachite_ore_2', 'malachite_ore_3', 'malachite_ore_4',
    'vanadinite_ore_1', 'vanadinite_ore_2', 'vanadinite_ore_3', 'vanadinite_ore_4',
]


class Task2AManipulation(Node):
    def __init__(self):
        super().__init__(
            'task2a_manipulation',
            parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)]
        )

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcp_callback, 10)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.joint_callback, 10)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.status_callback, 10)
        self.force_sub = self.create_subscription(Float32, '/ur7e/end_effector/force_magnitude', self.force_callback, 10)

        self.switch_cli = self.create_client(SwitchController, f'{servo_ns}/switch_controller')
        self.magnet_cli = self.create_client(SetBool, '/magnet')
        self.unlock_cli = self.create_client(Trigger, f'{servo_ns}/unlock_protective_stop')

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.tcp_pose = None
        self.tcp_quat = None
        self.joint_angles = [0.0] * 6
        self.arm_status = None
        self.force_magnitude = 0.0

        # State machine
        self.state = 'WAIT_FEEDBACK'
        self.switch_future = None
        self.timer_action_start = None
        self.unfold_tolerance = 0.04
        self.unlock_in_progress = False

        # Dynamic ore discovery & sequence
        self.ore_sequence = []
        self.ore_locations = {}
        self.discovered = False
        self.current_ore_idx = 0
        self.target_ore_coords = None
        self.drop_counts = {'azurite': 0, 'malachite': 0, 'vanadinite': 0}

        # Velocity smoothing
        self.current_v = [0.0, 0.0, 0.0]

        # 50 Hz control loop
        self.timer = self.create_timer(0.02, self.control_loop)
        self.get_logger().info('Task 2A Manipulation node initialized.')

    def tcp_callback(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        self.tcp_pose = (p.x, p.y, p.z)
        self.tcp_quat = (q.x, q.y, q.z, q.w)

    def joint_callback(self, msg: JointState):
        for i, name in enumerate(joint_names):
            if name in msg.name:
                idx = msg.name.index(name)
                self.joint_angles[i] = msg.position[idx]

    def status_callback(self, msg: Int32):
        self.arm_status = msg.data

    def force_callback(self, msg: Float32):
        self.force_magnitude = msg.data

    def switch_controller(self, activate_name, deactivate_name):
        if not self.switch_cli.service_is_ready():
            return
        req = SwitchController.Request()
        req.activate_controllers = [activate_name]
        req.deactivate_controllers = [deactivate_name]
        req.strictness = SwitchController.Request.BEST_EFFORT
        self.get_logger().info(f'Switching controller to {activate_name}...')
        self.switch_future = self.switch_cli.call_async(req)

    def set_magnet(self, state: bool):
        if self.magnet_cli.service_is_ready():
            req = SetBool.Request()
            req.data = state
            self.magnet_cli.call_async(req)

    def unlock_protective_stop(self):
        if self.unlock_cli.service_is_ready():
            req = Trigger.Request()
            future = self.unlock_cli.call_async(req)
            future.add_done_callback(self._unlock_done)

    def _unlock_done(self, future):
        try:
            res = future.result()
            self.get_logger().warn(f'Protective stop unlocked: {res.message}')
        except Exception:
            pass
        self.unlock_in_progress = False

    def compute_orientation_velocity(self, target_axis=(0.0, 0.0, -1.0)):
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
        wx = 1.8 * (cx / c_mag) * angle
        wy = 1.8 * (cy / c_mag) * angle
        wz = 1.8 * (cz / c_mag) * angle

        omag = math.sqrt(wx * wx + wy * wy + wz * wz)
        cap = 0.25
        if omag > cap:
            scale = cap / omag
            wx *= scale
            wy *= scale
            wz *= scale

        return wx, wy, wz

    def publish_zero_twist(self):
        self.current_v = [0.0, 0.0, 0.0]
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        self.twist_pub.publish(msg)

    def publish_zero_joint(self):
        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = joint_names
        msg.velocities = [0.0] * 6
        self.joint_pub.publish(msg)

    def move_towards(self, target_pos, max_speed=0.142, kp=2.5, max_accel=0.8, control_orientation=True):
        if self.tcp_pose is None:
            return 999.0
        dx = target_pos[0] - self.tcp_pose[0]
        dy = target_pos[1] - self.tcp_pose[1]
        dz = target_pos[2] - self.tcp_pose[2]
        dist = math.sqrt(dx*dx + dy*dy + dz*dz)

        if dist < 0.002:
            self.publish_zero_twist()
            return dist

        target_speed = min(max_speed, max(0.025, kp * dist))
        desired_vx = target_speed * (dx / dist)
        desired_vy = target_speed * (dy / dist)
        desired_vz = target_speed * (dz / dist)

        # Acceleration ramp to prevent joint velocity scaling warnings and torque spikes
        dt = 0.02
        max_dv = max_accel * dt
        new_vx = self.current_v[0] + max(-max_dv, min(max_dv, desired_vx - self.current_v[0]))
        new_vy = self.current_v[1] + max(-max_dv, min(max_dv, desired_vy - self.current_v[1]))
        new_vz = self.current_v[2] + max(-max_dv, min(max_dv, desired_vz - self.current_v[2]))
        self.current_v = [new_vx, new_vy, new_vz]

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.twist.linear.x = new_vx
        msg.twist.linear.y = new_vy
        msg.twist.linear.z = new_vz

        if control_orientation:
            # Active tool orientation keeping magnet face vertical
            wx, wy, wz = self.compute_orientation_velocity((0.0, 0.0, -1.0))
            msg.twist.angular.x = wx
            msg.twist.angular.y = wy
            msg.twist.angular.z = wz
        else:
            msg.twist.angular.x = 0.0
            msg.twist.angular.y = 0.0
            msg.twist.angular.z = 0.0

        self.twist_pub.publish(msg)
        return dist

    def discover_ores(self):
        found = []
        for name in CANDIDATE_ORE_NAMES:
            try:
                t = self.tf_buffer.lookup_transform(base_frame, name, Time())
                found.append(name)
                self.ore_locations[name] = (
                    t.transform.translation.x,
                    t.transform.translation.y,
                    t.transform.translation.z
                )
            except Exception:
                pass

        if len(found) >= 1:
            # Sort by kind: Azurite first, Malachite second, Vanadinite third
            type_order = {'azurite': 0, 'malachite': 1, 'vanadinite': 2}
            found.sort(key=lambda n: (type_order.get(n.split('_')[0], 99), n))
            self.ore_sequence = found
            if len(found) >= 4:
                self.discovered = True
                self.get_logger().info(f'Discovered all 4 ores: {self.ore_sequence}')
            else:
                self.get_logger().info(f'Discovered {len(found)} ores so far: {self.ore_sequence}', throttle_duration_sec=2.0)

    def control_loop(self):
        try:
            self._execute_control_loop()
        except Exception as e:
            self.get_logger().error(f'Unexpected error in control_loop: {e}')
            self.get_logger().error(traceback.format_exc())
            self.publish_zero_twist()

    def _execute_control_loop(self):
        now = self.get_clock().now()

        # Handle automatic recovery from protective stop if tripped
        if self.arm_status is not None and self.arm_status >= 20:
            if not self.unlock_in_progress:
                self.get_logger().warn(f'Protective stop detected (code {self.arm_status}). Requesting automatic unlock...')
                self.unlock_in_progress = True
                self.unlock_protective_stop()
            self.publish_zero_twist()
            return

        # Continuously scan for ores until all 4 discovered
        if not self.discovered:
            self.discover_ores()

        # ----------------- 1. INITIALIZATION & UNFOLDING -----------------
        if self.state == 'WAIT_FEEDBACK':
            if self.tcp_pose is not None and any(abs(j) > 0.01 for j in self.joint_angles):
                self.get_logger().info('Feedback received. Switching to joint controller...')
                self.state = 'SWITCH_TO_JOINT'
            return

        elif self.state == 'SWITCH_TO_JOINT':
            if self.switch_future is None:
                self.switch_controller(joint_controller, twist_controller)
            elif self.switch_future.done():
                self.switch_future = None
                self.get_logger().info('Joint controller active. Unfolding arm...')
                self.state = 'UNFOLDING'
            self.publish_zero_twist()
            return

        elif self.state == 'UNFOLDING':
            all_close = True
            velocities = []
            for i in range(6):
                diff = unfold_target[i] - self.joint_angles[i]
                if abs(diff) > self.unfold_tolerance:
                    all_close = False
                vel = max(-0.32, min(0.32, diff * 1.5))
                velocities.append(vel)

            if all_close:
                self.publish_zero_joint()
                self.get_logger().info('Arm unfolded to mid-range. Switching to twist controller...')
                self.state = 'SWITCH_TO_TWIST'
                return

            msg = JointJog()
            msg.header.stamp = now.to_msg()
            msg.joint_names = joint_names
            msg.velocities = velocities
            self.joint_pub.publish(msg)
            return

        elif self.state == 'SWITCH_TO_TWIST':
            if self.switch_future is None:
                self.switch_controller(twist_controller, joint_controller)
            elif self.switch_future.done():
                self.switch_future = None
                self.get_logger().info(f'Twist controller active. Ready to sort ores: {self.ore_sequence}')
                self.state = 'LOOKUP_ORE'
            self.publish_zero_joint()
            return

        # ----------------- 2. PICK AND PLACE STATE MACHINE -----------------
        if self.state == 'LOOKUP_ORE':
            if len(self.ore_sequence) > 0 and self.current_ore_idx >= len(self.ore_sequence):
                self.get_logger().info('*** ALL 4 ORES SORTED SUCCESSFULLY! Returning home. ***')
                self.state = 'MOVE_HOME'
                return

            if not self.ore_sequence:
                self.discover_ores()
                self.publish_zero_twist()
                return

            target_name = self.ore_sequence[self.current_ore_idx]
            # Refresh TF lookup if available
            try:
                t = self.tf_buffer.lookup_transform(base_frame, target_name, Time())
                self.ore_locations[target_name] = (
                    t.transform.translation.x,
                    t.transform.translation.y,
                    t.transform.translation.z
                )
            except Exception:
                pass

            if target_name in self.ore_locations:
                self.target_ore_coords = self.ore_locations[target_name]
                self.get_logger().info(f'Target {target_name} found at {self.target_ore_coords}. Approaching pre-grasp...')
                self.state = 'APPROACH_PREGRASP'
            else:
                self.publish_zero_twist()
            return

        elif self.state == 'APPROACH_PREGRASP':
            ox, oy, oz = self.target_ore_coords
            pregrasp_pos = (ox, oy, 0.0600)
            dist = self.move_towards(pregrasp_pos, max_speed=0.142)
            if dist < 0.025:
                self.publish_zero_twist()
                self.set_magnet(True)
                self.state = 'DESCEND_GRASP'
                self.get_logger().info(f'Pre-grasp reached over {self.ore_sequence[self.current_ore_idx]}. Magnet ON. Descending...')
            return

        elif self.state == 'DESCEND_GRASP':
            ox, oy, oz = self.target_ore_coords
            # Descend gently towards contact depth (3 mm into spring travel)
            grasp_pos = (ox, oy, oz - 0.003)

            dist = self.move_towards(grasp_pos, max_speed=0.028, max_accel=0.20, control_orientation=False)

            # Contact detection: light physical contact (2.5 N), reached depth, or within 3 mm
            if self.force_magnitude >= 2.5 or self.tcp_pose[2] <= (oz - 0.002) or dist < 0.003:
                self.publish_zero_twist()
                self.timer_action_start = now
                self.state = 'SEAL_MAGNET'
                self.get_logger().info(f'Grasp contact made for {self.ore_sequence[self.current_ore_idx]} (Force: {self.force_magnitude:.2f} N, z: {self.tcp_pose[2]:.4f}). Sealing...')
            return

        elif self.state == 'SEAL_MAGNET':
            self.publish_zero_twist()
            elapsed = (now - self.timer_action_start).nanoseconds / 1e9

            # Hold stationary for 0.35s to allow Gazebo DetachableJoint to latch and damp out oscillations
            if elapsed >= 0.35:
                self.state = 'LIFT_CLEAR'
                self.get_logger().info(f'Magnet sealed with {self.ore_sequence[self.current_ore_idx]}! Lifting off conveyor...')
            return

        # Stage 1 lift: gentle initial lift off the belt surface without twisting torque
        elif self.state == 'LIFT_CLEAR':
            ox, oy, oz = self.target_ore_coords
            clear_pos = (ox, oy, oz + 0.0800)
            dist = self.move_towards(clear_pos, max_speed=0.035, max_accel=0.25, control_orientation=False)
            if dist < 0.020 or self.tcp_pose[2] >= (oz + 0.0700):
                self.publish_zero_twist()
                self.state = 'LIFT_HIGH'
            return

        # Stage 2 lift: rapid ascent to transit clearance height
        elif self.state == 'LIFT_HIGH':
            ox, oy, _ = self.target_ore_coords
            lift_pos = (ox, oy, 0.3500)
            dist = self.move_towards(lift_pos, max_speed=0.135, max_accel=0.7, control_orientation=True)
            if dist < 0.030:
                self.publish_zero_twist()
                self.state = 'TRANSIT_TO_DROP'
                self.get_logger().info('Ore lifted safely. Moving to transit waypoint...')
            return

        elif self.state == 'TRANSIT_TO_DROP':
            dist = self.move_towards(transit_waypoint, max_speed=0.145)
            if dist < 0.035:
                self.publish_zero_twist()
                self.state = 'MOVE_TO_DROP'
                target_name = self.ore_sequence[self.current_ore_idx]
                ore_type = target_name.split('_')[0]
                self.get_logger().info(f'Cleared hopper transit. Navigating to {ore_type} container...')
            return

        elif self.state == 'MOVE_TO_DROP':
            target_name = self.ore_sequence[self.current_ore_idx]
            ore_type = target_name.split('_')[0]
            base_drop = container_drops[ore_type]
            k = self.drop_counts[ore_type]

            # Side-by-side offset along compartment length (X axis) to prevent ore stacking
            x_offset = -0.035 if k == 0 else (+0.035 if k == 1 else 0.0)
            target_drop = (base_drop[0] + x_offset, base_drop[1], base_drop[2])

            dist = self.move_towards(target_drop, max_speed=0.142)
            if dist < 0.025:
                self.publish_zero_twist()
                self.set_magnet(False)
                self.timer_action_start = now
                self.state = 'RELEASE_HOLD'
                self.get_logger().info(f'Positioned over {ore_type} container {target_drop}. Magnet OFF. Releasing ore...')
            return

        elif self.state == 'RELEASE_HOLD':
            self.publish_zero_twist()
            elapsed = (now - self.timer_action_start).nanoseconds / 1e9
            if elapsed >= 0.25:
                target_name = self.ore_sequence[self.current_ore_idx]
                ore_type = target_name.split('_')[0]
                self.drop_counts[ore_type] += 1
                self.state = 'TRANSIT_RETURN'
                self.get_logger().info(f'Ore dropped and settled in {ore_type} box. Returning to transit waypoint...')
            return

        elif self.state == 'TRANSIT_RETURN':
            dist = self.move_towards(transit_waypoint, max_speed=0.145)
            if dist < 0.035:
                self.publish_zero_twist()
                self.current_ore_idx += 1
                self.state = 'LOOKUP_ORE'
            return

        elif self.state == 'MOVE_HOME':
            dist = self.move_towards(home_pose, max_speed=0.142)
            if dist < 0.030:
                self.publish_zero_twist()
                self.state = 'FINISHED'
                self.get_logger().info('*** ALL OPERATIONS COMPLETE. ROBOT RESTING SAFELY. ***')
            return

        elif self.state == 'FINISHED':
            self.publish_zero_twist()


def main():
    rclpy.init(args=sys.argv)
    node = Task2AManipulation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_zero_twist()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
