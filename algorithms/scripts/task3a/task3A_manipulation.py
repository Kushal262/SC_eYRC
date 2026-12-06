#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 3A Manipulation of StrataCobot (SC) Theme (eYRC 2026-27).
*  It controls the UR7e robotic arm to pick and place the four ores into their respective
*  cargo containers and the ore package from the eBot deck into the ore crusher hopper,
*  coordinating the handover with the mobile eBot via /package_lifted.
*
*****************************************************************************************
'''

# Team ID:          3124
# Author List:		Kushal, Manav , Nihar
# Filename:		    task3A_manipulation.py
# Functions:
#                   main
# Nodes:            Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds, /package_lifted ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status,
#                                          /ur7e/end_effector/force_magnitude ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import itertools
import traceback
import numpy as np
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, Float32, Bool
from std_srvs.srv import SetBool, Trigger
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
import tf2_ros
from rclpy.time import Time


##################### TASK CONSTANTS #######################

servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'

base_frame = 'base_link'
tool_link = 'end_effector'

joint_names = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]

# Safe pre-unfold configuration over conveyor while initial TF targets load
pre_conveyor_q = [-1.40, -1.60, -1.75, -1.36, 1.5708, 1.5708]
MAX_JOINT_VEL = 0.585    # Strict margin under 0.60 rad/s organizer limit
MAX_JOINT_ACCEL = 0.740  # Strict margin under 0.80 rad/s^2 organizer limit
PAN_WRAP_LIMIT = 6.10    # Safe margin inside [-2*pi, +2*pi] (URDF limit +-6.2832)

# Safe corridor waypoints clearing central hopper structure comfortably for each ore type
corridor_waypoints = {
    'azurite':    (-0.2800, 0.0000, 0.3600),
    'malachite':  (-0.3300, 0.0000, 0.3600),
    'vanadinite': (-0.4200, 0.0000, 0.3600),
}
default_corridor = (-0.3300, 0.0000, 0.3600)

# Rest / Home position
home_pose = (-0.4085, -0.5379, 0.2500)

# Container compartment drop centers in base_link (x, y, z)
# 1st box (farthest, top): Vanadinite (orange)
# 2nd box (middle): Malachite (green)
# 3rd box (nearest, bottom): Azurite (blue)
container_drops = {
    'vanadinite': (-0.5800, 0.6400, 0.2300),
    'malachite':  (-0.3300, 0.6600, 0.2300),
    'azurite':    (-0.0280, 0.6600, 0.2300),
}

# Ore crusher hopper drop waypoints in base_link (x, y, z)
# Hopper rim spans X in [-1.25, -0.65], Z = 0.21m - 0.23m. Funnel cavity center X ≈ -0.94m.
# Drop waypoint deep inside funnel cavity with 25 deg forward tilt for safe reach (elbow ~39 deg)
hopper_drop = (-0.7800, -0.0200, 0.3500)
hopper_tilt_axis = (-0.4226, 0.0000, -0.9063)  # 25 deg forward tilt towards -X

# Candidate ore frame names to scan in TF
CANDIDATE_ORE_NAMES = [
    'azurite_ore_1', 'azurite_ore_2', 'azurite_ore_3', 'azurite_ore_4',
    'malachite_ore_1', 'malachite_ore_2', 'malachite_ore_3', 'malachite_ore_4',
    'vanadinite_ore_1', 'vanadinite_ore_2', 'vanadinite_ore_3', 'vanadinite_ore_4',
]


##################### UR7E KINEMATICS HELPERS #######################

def _rpy_to_mat(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _make_tf(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = _rpy_to_mat(*rpy)
    t[:3, 3] = xyz
    return t


_UR7E_ORIGINS = [
    _make_tf([0.0, 0.0, 0.1625], [0.0, 0.0, 0.0]),
    _make_tf([0.0, 0.0, 0.0], [math.pi / 2.0, 0.0, 0.0]),
    _make_tf([-0.425, 0.0, 0.0], [0.0, 0.0, 0.0]),
    _make_tf([-0.3922, 0.0, 0.1333], [0.0, 0.0, 0.0]),
    _make_tf([0.0, -0.0997, 0.0], [math.pi / 2.0, 0.0, 0.0]),
    _make_tf([0.0, 0.0996, 0.0], [1.570796326589793, math.pi, math.pi]),
]
_T_W3_TOOL0 = (
    _make_tf([0.0, 0.0, 0.0], [0.0, -math.pi / 2.0, -math.pi / 2.0])
    @ _make_tf([0.0, 0.0, 0.0], [math.pi / 2.0, 0.0, math.pi / 2.0])
)
_T_TOOL0_TCP = _make_tf([0.0, 0.0, 0.02041], [0.0, 0.0, 0.0])

_SEED_CONVEYOR = np.array([-1.50, -1.50, -1.60, -1.60, 1.5708, 1.5708])
_SEED_CONTAINER = np.array([-4.10, -2.20, -1.50, -1.00, 1.5708, 1.5708])
_SEED_EBOT = np.array([-6.06, -1.85, -1.55, -1.30, 1.5708, 1.5708])
_SEED_HOPPER = np.array([-2.93, -2.22, -1.19, -0.88, 1.4830, 1.5708])


def ur7e_fk_all(q):
    '''Computes UR7e joint transforms, tool0 transform, and TCP transform in base_link.'''
    t = np.eye(4)
    frames = []
    for i in range(6):
        c, s = math.cos(q[i]), math.sin(q[i])
        rz = np.array([
            [c, -s, 0.0, 0.0],
            [s,  c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        t = t @ _UR7E_ORIGINS[i] @ rz
        frames.append(t)
    t_tool0 = t @ _T_W3_TOOL0
    t_tcp = t_tool0 @ _T_TOOL0_TCP
    return frames, t_tool0, t_tcp


def ur7e_jacobian_5dof(q, target_z=(0.0, 0.0, -1.0)):
    '''Computes 5x6 Jacobian (3 pos + 2 tilt orthogonal to target_z) and orthonormal axes.'''
    tz = np.asarray(target_z, dtype=float)
    tz /= max(1e-9, np.linalg.norm(tz))
    ref = np.array([1.0, 0.0, 0.0]) if abs(tz[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(tz, ref)
    u /= np.linalg.norm(u)
    v = np.cross(tz, u)

    frames, t_tool0, _ = ur7e_fk_all(q)
    p_e = t_tool0[:3, 3]
    z_e = t_tool0[:3, 2]
    j = np.zeros((5, 6))
    for i in range(6):
        p_i = frames[i][:3, 3]
        z_i = frames[i][:3, 2]
        j[:3, i] = np.cross(z_i, p_e - p_i)
        j[3, i] = float(np.dot(u, z_i))
        j[4, i] = float(np.dot(v, z_i))
    return j, p_e, z_e, tz, u, v


def ur7e_ik_5dof(target_pos, q_seed, target_z=(0.0, 0.0, -1.0), keep_q5=1.5708):
    '''Solves 5-DOF damped-least-squares IK keeping elbow in [-2.62, -0.22] and wrist_2 near +pi/2.'''
    target_pos = np.asarray(target_pos, dtype=float)
    q = np.array(q_seed, dtype=float)
    for _ in range(40):
        j, p_e, z_e, tz, u, v = ur7e_jacobian_5dof(q, target_z)
        err_p = target_pos - p_e
        w_err = np.cross(z_e, tz)
        err = np.array([err_p[0], err_p[1], err_p[2], float(np.dot(u, w_err)), float(np.dot(v, w_err))])
        if np.linalg.norm(err_p) < 1e-4 and np.linalg.norm(w_err) < 1e-3:
            break
        jjt = j @ j.T + 0.0004 * np.eye(5)
        j_pinv = j.T @ np.linalg.inv(jjt)
        dq_task = j_pinv @ err
        null_proj = np.eye(6) - j_pinv @ j
        grad = np.zeros(6)
        grad[5] = 0.5 * (keep_q5 - q[5])
        if q[2] < -2.40:
            grad[2] = 0.5 * (-2.40 - q[2])
        dq = dq_task + null_proj @ grad
        scale = min(1.0, 0.25 / max(1e-9, float(np.max(np.abs(dq)))))
        q = q + scale * dq
        for i in (0, 3, 5):
            while q[i] - q_seed[i] > math.pi:
                q[i] -= 2.0 * math.pi
            while q[i] - q_seed[i] < -math.pi:
                q[i] += 2.0 * math.pi
    return q


def ur7e_is_config_safe(q, check_ebot=False):
    '''Checks joint safety bounds and clears arena obstacles (pedestal, hopper, rover, conveyor, optional eBot).'''
    if q[2] < -2.64 or q[2] > -0.18:
        return False
    if q[4] < 0.80 or q[4] > 2.30:
        return False
    frames, t_tool0, t_tcp = ur7e_fk_all(q)
    pts = [
        ('upper_mid', 0.5 * (frames[1][:3, 3] + frames[2][:3, 3]), 0.045),
        ('elbow',     frames[2][:3, 3], 0.045),
        ('fore_mid',  0.5 * (frames[2][:3, 3] + frames[3][:3, 3]), 0.045),
        ('wrist_1',   frames[3][:3, 3], 0.045),
        ('wrist_2',   frames[4][:3, 3], 0.045),
        ('wrist_3',   frames[5][:3, 3], 0.045),
        ('tool0',     t_tool0[:3, 3], 0.020),
        ('tcp',       t_tcp[:3, 3], 0.020),
    ]
    for name, p, rad in pts:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if -0.488 - rad <= x <= 0.098 + rad and -0.328 - rad <= y <= 0.328 + rad:
            if name != 'upper_mid' and z < 0.089 + rad:
                return False
        if -1.30 - rad <= x <= -0.60 + rad and -0.45 - rad <= y <= 0.45 + rad:
            if z < 0.229 + rad:
                return False
        if -0.961 - rad <= x <= 0.135 + rad and 0.414 - rad <= y <= 0.963 + rad:
            if z < 0.004 + rad:
                return False
        if -0.25 - rad <= x <= 0.25 + rad and -1.0 <= y <= -0.40:
            if z < -0.142 + (0.01 if rad < 0.03 else 0.04):
                return False
        if check_ebot and 0.42 - rad <= x <= 0.92 + rad and -0.32 - rad <= y <= 0.32 + rad:
            if z < 0.285 + (0.01 if rad < 0.03 else 0.03):
                return False
    return True


def ur7e_best_pan_wrap(q_curr, q_goal):
    '''Selects the shortest shoulder_pan wrap within PAN_WRAP_LIMIT.'''
    q_curr = np.asarray(q_curr, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    candidates = []
    for k in (-1, 0, 1):
        cand = q_goal.copy()
        cand[0] += k * 2.0 * math.pi
        if -PAN_WRAP_LIMIT <= cand[0] <= PAN_WRAP_LIMIT:
            candidates.append((abs(float(cand[0] - q_curr[0])), cand))
    if not candidates:
        return q_goal
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


##################### CLASS DEFINITION #######################

class Task3AManipulation(Node):
    '''
    ___CLASS___

    Description:    Node that controls the UR7e robotic arm to pick and sort ores into
                    cargo containers and pick the ore package from the eBot deck into
                    the ore crusher hopper.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class Task3AManipulation
        '''
        super().__init__(
            'task3a_manipulation',
            parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)]
        )

        latched_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL
        )

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)
        self.lifted_pub = self.create_publisher(Bool, '/package_lifted', latched_qos)

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcp_callback, 10)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.joint_callback, 10)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.status_callback, 10)
        self.force_sub = self.create_subscription(Float32, '/ur7e/end_effector/force_magnitude', self.force_callback, 10)

        ############ Service CLIENTS ############

        self.switch_cli = self.create_client(SwitchController, f'{servo_ns}/switch_controller')
        self.magnet_cli = self.create_client(SetBool, '/magnet')
        self.unlock_cli = self.create_client(Trigger, f'{servo_ns}/unlock_protective_stop')

        ############ TF LISTENER ############

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        ############ State VARIABLES ############

        self.tcp_pose = None
        self.tcp_quat = None
        self.joint_angles = [0.0] * 6
        self.arm_status = None
        self.force_magnitude = 0.0

        # State machine
        self.state = 'WAIT_FEEDBACK'
        self.switch_future = None
        self.timer_action_start = None
        self.unfold_tolerance = 0.055
        self.unlock_in_progress = False

        # Dynamic ore discovery & sequence
        self.ore_sequence = []
        self.ore_locations = {}
        self.ores_discovered = False
        self.current_ore_idx = 0
        self.target_ore_coords = None
        self.drop_counts = {'azurite': 0, 'malachite': 0, 'vanadinite': 0}

        # Ore package tracking & state
        self.package_coords = None
        self.package_picked = False
        self.package_dropped = False
        self.package_signal_sent = False

        # Blended path execution state
        self.active_path = []
        self.path_idx = 0
        self.path_target_axis = (0.0, 0.0, -1.0)
        self.path_next_state = None
        self.path_speed = 0.234

        # Joint-space path & resolved-rate state
        self.joint_path = []
        self.joint_path_idx = 0
        self.joint_path_next_state = None
        self.joint_path_stop_tol = 0.022
        self.joint_path_has_lift = False
        self.joint_path_dq_tol = 0.15
        self.sequence_optimized = False
        self.unfold_start_time = None
        self.current_drop_pos = None
        self.last_unlock_time = None

        # Velocity smoothing
        self.current_v = [0.0, 0.0, 0.0]
        self.current_dq = [0.0] * 6

        # 50 Hz control loop
        self.timer = self.create_timer(0.02, self.control_loop)
        self.get_logger().info('Task 3A Manipulation node initialized.')


    def tcp_callback(self, msg: PoseStamped):
        '''
        Description:    Callback receiving tool center point (TCP) pose.

        Args:
            msg (PoseStamped): Pose message
        '''
        p = msg.pose.position
        q = msg.pose.orientation
        self.tcp_pose = (p.x, p.y, p.z)
        self.tcp_quat = (q.x, q.y, q.z, q.w)


    def joint_callback(self, msg: JointState):
        '''
        Description:    Callback receiving joint angles.

        Args:
            msg (JointState): JointState message
        '''
        for i, name in enumerate(joint_names):
            if name in msg.name:
                idx = msg.name.index(name)
                self.joint_angles[i] = msg.position[idx]


    def status_callback(self, msg: Int32):
        '''
        Description:    Callback receiving arm status code.

        Args:
            msg (Int32): Arm status integer message
        '''
        self.arm_status = msg.data


    def force_callback(self, msg: Float32):
        '''
        Description:    Callback receiving force sensor magnitude at end-effector.

        Args:
            msg (Float32): Force magnitude in Newtons
        '''
        self.force_magnitude = msg.data


    def switch_controller(self, activate_name, deactivate_name):
        '''
        Description:    Calls switch_controller service to switch between joint and twist controllers.

        Args:
            activate_name (str): Name of controller to activate
            deactivate_name (str): Name of controller to deactivate
        '''
        if not self.switch_cli.service_is_ready():
            return
        req = SwitchController.Request()
        req.activate_controllers = [activate_name]
        req.deactivate_controllers = [deactivate_name]
        req.strictness = SwitchController.Request.BEST_EFFORT
        self.get_logger().info(f'Switching controller to {activate_name}...')
        self.switch_future = self.switch_cli.call_async(req)


    def set_magnet(self, state: bool):
        '''
        Description:    Energises or de-energises the magnetic end-effector.

        Args:
            state (bool): True to energise, False to release
        '''
        if self.magnet_cli.service_is_ready():
            req = SetBool.Request()
            req.data = state
            self.magnet_cli.call_async(req)


    def unlock_protective_stop(self):
        '''
        Description:    Requests automatic unlock from protective stop latch.
        '''
        if self.unlock_cli.service_is_ready():
            req = Trigger.Request()
            future = self.unlock_cli.call_async(req)
            future.add_done_callback(self._unlock_done)


    def _unlock_done(self, future):
        '''
        Description:    Callback when unlock service call completes.

        Args:
            future: Service response future
        '''
        try:
            res = future.result()
            self.get_logger().warn(f'Protective stop unlock result: {res.message}')
        except Exception:
            pass
        self.unlock_in_progress = False


    def compute_orientation_velocity(self, target_axis=(0.0, 0.0, -1.0)):
        '''
        Description:    Computes angular velocity to keep the magnet face aligned with target vector.

        Args:
            target_axis (tuple): Target Z-axis vector

        Returns:
            tuple: (wx, wy, wz) angular velocities in rad/s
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
        wx = 2.0 * (cx / c_mag) * angle
        wy = 2.0 * (cy / c_mag) * angle
        wz = 2.0 * (cz / c_mag) * angle

        omag = math.sqrt(wx * wx + wy * wy + wz * wz)
        cap = 0.500
        if omag > cap:
            scale = cap / omag
            wx *= scale
            wy *= scale
            wz *= scale

        return wx, wy, wz


    def publish_twist(self, vx, vy, vz, wx=0.0, wy=0.0, wz=0.0):
        '''
        Description:    Publishes linear and angular twist with strict magnitude clamping
                        to prevent controller rejection (max linear: 0.235 m/s, max angular: 0.52 rad/s).
        '''
        lin_speed = math.sqrt(vx*vx + vy*vy + vz*vz)
        if lin_speed > 0.235:
            scale = 0.235 / lin_speed
            vx *= scale
            vy *= scale
            vz *= scale

        ang_speed = math.sqrt(wx*wx + wy*wy + wz*wz)
        if ang_speed > 0.520:
            scale = 0.520 / ang_speed
            wx *= scale
            wy *= scale
            wz *= scale

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.twist.linear.x = vx
        msg.twist.linear.y = vy
        msg.twist.linear.z = vz
        msg.twist.angular.x = wx
        msg.twist.angular.y = wy
        msg.twist.angular.z = wz
        self.twist_pub.publish(msg)


    def publish_zero_twist(self):
        '''
        Description:    Publishes zero linear and angular velocities on /delta_twist_cmds.
        '''
        self.current_v = [0.0, 0.0, 0.0]
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        self.twist_pub.publish(msg)


    def publish_zero_joint(self):
        '''
        Description:    Publishes zero joint velocities on /delta_joint_cmds.
        '''
        self.current_dq = [0.0] * 6
        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = joint_names
        msg.velocities = [0.0] * 6
        self.joint_pub.publish(msg)


    def publish_joint_vel(self, target_dq):
        '''
        Description:    Publishes joint velocities on /delta_joint_cmds with strict velocity
                        (<= 0.585 rad/s) and acceleration (<= 0.740 rad/s^2) limits.
        '''
        dt = 0.02
        max_dv = MAX_JOINT_ACCEL * dt
        clamped = []
        for i in range(6):
            des = max(-MAX_JOINT_VEL, min(MAX_JOINT_VEL, float(target_dq[i])))
            dv = max(-max_dv, min(max_dv, des - self.current_dq[i]))
            val = max(-MAX_JOINT_VEL, min(MAX_JOINT_VEL, self.current_dq[i] + dv))
            clamped.append(val)
        self.current_dq = clamped

        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = joint_names
        msg.velocities = clamped
        self.joint_pub.publish(msg)


    def _is_segment_safe(self, q_a, q_b, check_ebot=False, arm_lead=1.0):
        '''Checks joint interpolation between q_a and q_b (with optional arm_lead on joints 1..5).'''
        for step in range(1, 10):
            s = step / 10.0
            s_arm = min(1.0, s * arm_lead)
            q_i = (1.0 - s_arm) * q_a + s_arm * q_b
            q_i[0] = (1.0 - s) * float(q_a[0]) + s * float(q_b[0])
            if not ur7e_is_config_safe(q_i, check_ebot=check_ebot):
                return False
        return True


    def compute_swing_waypoints(
        self,
        q_start,
        goal_xyz,
        goal_seed,
        target_axis=(0.0, 0.0, -1.0),
        lift_xyz=None,
        via_r=0.48,
        via_z=0.33,
        check_ebot=None,
        keep_seed_pan=False,
    ):
        '''
        Description:    Computes a fast, collision-free joint-space waypoint sequence from q_start
                        to goal_xyz using direct chords when safe and elevated via-points over obstacles.
        '''
        q_start_arr = np.asarray(q_start, dtype=float)
        q_ik = ur7e_ik_5dof(goal_xyz, goal_seed, target_axis)
        wrap_ref = np.asarray(goal_seed, dtype=float) if keep_seed_pan else q_start_arr
        q_goal = ur7e_best_pan_wrap(wrap_ref, q_ik)

        ebot_present = (self.package_coords is not None and not self.package_picked) if check_ebot is None else bool(check_ebot)
        pan_mid = 0.5 * float(q_start_arr[0] + q_goal[0])
        crossing_hopper = (abs(float(q_goal[0] - q_start_arr[0])) > 1.0) and (math.cos(pan_mid) < -0.1)

        waypoints = []
        has_lift = False
        q_ref = q_start_arr
        if lift_xyz is not None:
            lx, ly, lz = lift_xyz
            # Clear conveyor / hopper corner vertically before swinging across -X
            safe_lz = max(lz, 0.24) if crossing_hopper else max(lz, 0.04)
            q_lift = ur7e_best_pan_wrap(q_start_arr, ur7e_ik_5dof((lx, ly, safe_lz), q_start_arr))
            waypoints.append((q_lift, 0.045))
            has_lift = True
            q_ref = q_lift
            if not keep_seed_pan:
                q_goal = ur7e_best_pan_wrap(q_ref, q_ik)
            pan_mid = 0.5 * float(q_ref[0] + q_goal[0])

        # Skip unnecessary intermediate via-point when direct joint chord is collision-free
        direct_ok = (
            abs(float(q_goal[0] - q_ref[0])) <= 0.85
            or self._is_segment_safe(q_ref, q_goal, check_ebot=ebot_present, arm_lead=1.0)
        )
        if not direct_ok:
            z_base = max(via_z, 0.36 if math.cos(pan_mid) < -0.1 else via_z)
            q_via_best = None
            for r_try, z_try in ((0.42, z_base), (0.38, max(z_base, 0.36))):
                p_via = (r_try * math.cos(pan_mid), r_try * math.sin(pan_mid), z_try)
                seed_mid = 0.5 * (q_ref + q_goal)
                seed_mid[0] = pan_mid
                q_cand = ur7e_best_pan_wrap(seed_mid, ur7e_ik_5dof(p_via, seed_mid))
                if (
                    self._is_segment_safe(q_ref, q_cand, check_ebot=ebot_present, arm_lead=1.5)
                    and self._is_segment_safe(q_cand, q_goal, check_ebot=ebot_present, arm_lead=1.0)
                ):
                    q_via_best = q_cand
                    break
            if q_via_best is None:
                if (not has_lift) and (self.tcp_pose is not None):
                    p_lift_auto = (self.tcp_pose[0], self.tcp_pose[1], max(self.tcp_pose[2] + 0.07, 0.27))
                    q_lift = ur7e_best_pan_wrap(q_ref, ur7e_ik_5dof(p_lift_auto, q_ref))
                    waypoints.append((q_lift, 0.045))
                    has_lift = True
                    q_ref = q_lift
                p_via = (0.38 * math.cos(pan_mid), 0.38 * math.sin(pan_mid), max(z_base, 0.36))
                seed_mid = 0.5 * (q_ref + q_goal)
                seed_mid[0] = pan_mid
                q_via_best = ur7e_best_pan_wrap(seed_mid, ur7e_ik_5dof(p_via, seed_mid))
            waypoints.append((q_via_best, 0.14))

        waypoints.append((q_goal, 0.02))
        return waypoints, has_lift


    def start_joint_path(self, path_info, next_state=None, stop_tol=0.028, dq_tol=0.15):
        '''
        Description:    Begins executing a continuous decoupled-pan joint-space trajectory.
        '''
        if isinstance(path_info, tuple) and len(path_info) == 2 and isinstance(path_info[1], bool):
            waypoints, has_lift = path_info
        else:
            waypoints, has_lift = path_info, False
        self.joint_path = [(np.asarray(q, dtype=float), float(tol)) for q, tol in waypoints]
        self.joint_path_idx = 0
        self.joint_path_next_state = next_state
        self.joint_path_stop_tol = float(stop_tol)
        self.joint_path_has_lift = bool(has_lift)
        self.joint_path_dq_tol = float(dq_tol)
        self.state = 'FOLLOW_JOINT_PATH'


    def follow_joint_path(self):
        '''
        Description:    Tracks self.joint_path with continuous-pan cruise and synchronized arm pacing.
        '''
        if not self.joint_path:
            self.publish_zero_joint()
            return

        q_curr = np.asarray(self.joint_angles, dtype=float)
        n_wp = len(self.joint_path)
        q_final = self.joint_path[-1][0]
        pan_dir = 1.0 if float(q_final[0] - q_curr[0]) >= 0.0 else -1.0

        while self.joint_path_idx < n_wp - 1:
            q_wp, tol = self.joint_path[self.joint_path_idx]
            is_lift_step = (self.joint_path_has_lift and self.joint_path_idx == 0)
            if float(np.max(np.abs(q_wp - q_curr))) <= tol:
                self.joint_path_idx += 1
            elif (
                (not is_lift_step)
                and ((float(q_curr[0] - q_wp[0]) * pan_dir) >= -0.05)
                and (float(np.max(np.abs(q_wp[1:] - q_curr[1:]))) <= max(tol, 0.14))
            ):
                self.joint_path_idx += 1
            else:
                break

        q_goal, _ = self.joint_path[self.joint_path_idx]
        err = q_goal - q_curr
        max_err = float(np.max(np.abs(err)))
        is_last = (self.joint_path_idx == n_wp - 1)
        is_lift_step = (self.joint_path_has_lift and self.joint_path_idx == 0 and n_wp > 1)

        if is_last and max_err <= self.joint_path_stop_tol and max(abs(d) for d in self.current_dq) <= self.joint_path_dq_tol:
            self.publish_zero_joint()
            next_st = self.joint_path_next_state
            self.joint_path = []
            if next_st:
                self.timer_action_start = self.get_clock().now()
                self.state = next_st
            return

        v_des = [0.0] * 6
        if is_lift_step:
            t_min = max(max_err / MAX_JOINT_VEL, 0.04)
            q_next, _ = self.joint_path[1]
            for i in range(6):
                same_dir = (float(q_next[i] - q_goal[i]) * float(err[i])) > 0.0
                if same_dir:
                    v_lim = MAX_JOINT_VEL
                else:
                    v_lim = min(MAX_JOINT_VEL, math.sqrt(2.0 * 0.62 * (abs(float(err[i])) + 0.05)))
                v_des[i] = max(-v_lim, min(v_lim, float(err[i]) / t_min))
            self.publish_joint_vel(v_des)
            return

        # Continuous decoupled shoulder_pan toward q_final[0] so swings never brake at mid-via
        err_pan = float(q_final[0] - q_curr[0])
        v_lim0 = min(MAX_JOINT_VEL, max(0.055, math.sqrt(2.0 * 0.68 * abs(err_pan))))
        t_pan = max(abs(err_pan) / MAX_JOINT_VEL, 0.04)
        v_des[0] = max(-v_lim0, min(v_lim0, err_pan / t_pan))

        max_err_arm = float(np.max(np.abs(err[1:])))
        if is_last:
            # Synchronize final arm descent/reach with pan completion to preserve obstacle clearance
            t_pace = max(abs(err_pan) / MAX_JOINT_VEL, max_err_arm / MAX_JOINT_VEL, 0.04)
            for i in range(1, 6):
                v_lim = min(MAX_JOINT_VEL, max(0.055, math.sqrt(2.0 * 0.68 * abs(float(err[i])))))
                v_des[i] = max(-v_lim, min(v_lim, float(err[i]) / t_pace))
        else:
            t_arm = max(max_err_arm / MAX_JOINT_VEL, 0.04)
            q_next, _ = self.joint_path[self.joint_path_idx + 1]
            for i in range(1, 6):
                same_dir = (float(q_next[i] - q_goal[i]) * float(err[i])) > 0.0
                if same_dir:
                    v_lim = MAX_JOINT_VEL
                else:
                    v_lim = min(MAX_JOINT_VEL, math.sqrt(2.0 * 0.68 * (abs(float(err[i])) + 0.05)))
                v_des[i] = max(-v_lim, min(v_lim, float(err[i]) / t_arm))
        self.publish_joint_vel(v_des)


    def move_cartesian_joint(self, target_pos, vz_override=None, kp_xy=4.8, kp_z=2.8, min_vz=0.025, max_vz=0.12, target_axis=(0.0, 0.0, -1.0)):
        '''
        Description:    Resolved-rate 5-DOF Jacobian control on /delta_joint_cmds for vertical
                        contact descents and deck lift-off using live TCP feedback.
        '''
        q_curr = np.asarray(self.joint_angles, dtype=float)
        j, p_fk, z_e, tz, u, v = ur7e_jacobian_5dof(q_curr, target_axis)
        p_e = np.asarray(self.tcp_pose, dtype=float) if self.tcp_pose is not None else p_fk

        dx = float(target_pos[0] - p_e[0])
        dy = float(target_pos[1] - p_e[1])
        dz = float(target_pos[2] - p_e[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        vx = max(-0.14, min(0.14, kp_xy * dx))
        vy = max(-0.14, min(0.14, kp_xy * dy))
        if vz_override is not None:
            vz = vz_override
        elif abs(dz) < 1e-4:
            vz = 0.0
        elif dz < 0.0:
            vz = max(-max_vz, min(-min_vz, kp_z * dz))
        else:
            vz = min(max_vz, max(min_vz, kp_z * dz))
        w_err = 2.0 * np.cross(z_e, tz)
        v_task = np.array([vx, vy, vz, float(np.dot(u, w_err)), float(np.dot(v, w_err))])

        jjt = j @ j.T + 0.0025 * np.eye(5)
        dq = j.T @ np.linalg.solve(jjt, v_task)
        max_dq = float(np.max(np.abs(dq)))
        if max_dq > MAX_JOINT_VEL:
            dq = dq * (MAX_JOINT_VEL / max_dq)
        self.publish_joint_vel(dq)
        return dist


    def optimize_ore_sequence(self):
        '''
        Description:    Computes the minimum-joint-travel ordering over all discovered ores
                        using global permutation evaluation, placing a near-eBot drop before handover.
        '''
        names = list(self.ore_sequence)
        if len(names) <= 1:
            return
        q_start = np.asarray(self.joint_angles, dtype=float)
        ore_q = {}
        drop_q = {}
        for name in names:
            ox, oy, oz = self.ore_locations[name]
            ore_q[name] = ur7e_ik_5dof((ox, oy, oz + 0.050), _SEED_CONVEYOR)
            otype = name.split('_')[0]
            bx, by, bz = container_drops[otype]
            drop_q[name] = ur7e_ik_5dof((bx, by, bz), _SEED_CONTAINER)

        q_ebot_est = ur7e_ik_5dof((0.62, 0.0, 0.29), _SEED_EBOT)
        q_hop_est = ur7e_ik_5dof(hopper_drop, _SEED_HOPPER, hopper_tilt_axis)
        if q_hop_est[0] > 0.0:
            q_hop_est[0] -= 2.0 * math.pi
        handover_idx = min(2, len(names) - 1) if len(names) >= 3 else len(names) - 1

        best_cost = 1e9
        best_perm = tuple(names)
        for perm in itertools.permutations(names):
            cost = 0.0
            q_c = q_start
            for idx, name in enumerate(perm):
                qo = ur7e_best_pan_wrap(q_c, ore_q[name])
                cost += abs(float(qo[0] - q_c[0])) + 0.25 * float(np.max(np.abs(qo[1:] - q_c[1:])))
                qd = ur7e_best_pan_wrap(qo, drop_q[name])
                cost += abs(float(qd[0] - qo[0])) + 0.25 * float(np.max(np.abs(qd[1:] - qo[1:])))
                q_c = qd
                if idx == handover_idx:
                    qe = ur7e_best_pan_wrap(q_c, q_ebot_est)
                    qh = ur7e_best_pan_wrap(qe, q_hop_est)
                    cost += abs(float(qe[0] - q_c[0])) + abs(float(qh[0] - qe[0]))
                    q_c = qh
            if cost < best_cost:
                best_cost = cost
                best_perm = perm

        self.ore_sequence = list(best_perm)
        self.get_logger().info(f'Optimized ore sequence (cost={best_cost:.2f} rad): {self.ore_sequence}')


    def move_towards(self, target_pos, max_speed=0.200, kp=2.5, max_accel=1.6, control_orientation=True, target_axis=(0.0, 0.0, -1.0)):
        '''
        Description:    Moves the tool center point toward a target position with speed clamping.
        '''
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

        dt = 0.02
        max_dv = max_accel * dt
        new_vx = self.current_v[0] + max(-max_dv, min(max_dv, desired_vx - self.current_v[0]))
        new_vy = self.current_v[1] + max(-max_dv, min(max_dv, desired_vy - self.current_v[1]))
        new_vz = self.current_v[2] + max(-max_dv, min(max_dv, desired_vz - self.current_v[2]))
        self.current_v = [new_vx, new_vy, new_vz]

        if control_orientation:
            wx, wy, wz = self.compute_orientation_velocity(target_axis)
        else:
            wx, wy, wz = 0.0, 0.0, 0.0

        self.publish_twist(new_vx, new_vy, new_vz, wx, wy, wz)
        return dist


    def start_blended_path(self, waypoints, target_axis=(0.0, 0.0, -1.0), max_speed=0.234, next_state=None):
        '''
        Description:    Initializes a continuous 3D blended trajectory through the given waypoints.
        '''
        self.active_path = list(waypoints)
        self.path_idx = 0
        self.path_target_axis = target_axis
        self.path_speed = min(max_speed, 0.234)
        self.path_next_state = next_state
        self.state = 'FOLLOW_BLENDED_PATH'


    def follow_blended_path(self):
        '''
        Description:    Tracks active 3D path, blending corners smoothly without stopping
                        at intermediate points, simultaneously coordinating orientation.
        '''
        if not self.active_path or self.tcp_pose is None:
            self.publish_zero_twist()
            return

        n_pts = len(self.active_path)
        while self.path_idx < n_pts - 1:
            wx, wy, wz = self.active_path[self.path_idx]
            d = math.sqrt(
                (self.tcp_pose[0] - wx) ** 2 +
                (self.tcp_pose[1] - wy) ** 2 +
                (self.tcp_pose[2] - wz) ** 2
            )
            # Corner blending radius: when within 0.125 m of intermediate waypoint, advance to next
            if d < 0.125:
                self.path_idx += 1
            else:
                break

        target_wp = self.active_path[self.path_idx]
        dx = target_wp[0] - self.tcp_pose[0]
        dy = target_wp[1] - self.tcp_pose[1]
        dz = target_wp[2] - self.tcp_pose[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        is_final = (self.path_idx == n_pts - 1)
        if is_final and dist < 0.028:
            self.publish_zero_twist()
            next_st = self.path_next_state
            self.active_path = []
            if next_st:
                self.timer_action_start = self.get_clock().now()
                self.state = next_st
            return

        # Continuous high speed through intermediate waypoints; proportional deceleration only at final goal
        if is_final:
            target_v = min(self.path_speed, max(0.035, 3.0 * dist))
        else:
            target_v = self.path_speed

        if dist < 1e-4:
            desired_vx, desired_vy, desired_vz = 0.0, 0.0, 0.0
        else:
            desired_vx = target_v * (dx / dist)
            desired_vy = target_v * (dy / dist)
            desired_vz = target_v * (dz / dist)

        dt = 0.02
        max_dv = 1.6 * dt
        new_vx = self.current_v[0] + max(-max_dv, min(max_dv, desired_vx - self.current_v[0]))
        new_vy = self.current_v[1] + max(-max_dv, min(max_dv, desired_vy - self.current_v[1]))
        new_vz = self.current_v[2] + max(-max_dv, min(max_dv, desired_vz - self.current_v[2]))
        self.current_v = [new_vx, new_vy, new_vz]

        wx, wy, wz = self.compute_orientation_velocity(self.path_target_axis)
        self.publish_twist(new_vx, new_vy, new_vz, wx, wy, wz)


    def scan_tf_targets(self):
        '''
        Description:    Scans TF buffer for candidate conveyor ores and the ore_package frame.
        '''
        if not self.ores_discovered:
            found_ores = []
            for name in CANDIDATE_ORE_NAMES:
                try:
                    t = self.tf_buffer.lookup_transform(base_frame, name, Time())
                    found_ores.append(name)
                    self.ore_locations[name] = (
                        t.transform.translation.x,
                        t.transform.translation.y,
                        t.transform.translation.z
                    )
                except Exception:
                    pass

            if len(found_ores) >= 1:
                type_order = {'azurite': 0, 'malachite': 1, 'vanadinite': 2}
                found_ores.sort(key=lambda n: (type_order.get(n.split('_')[0], 99), n))
                self.ore_sequence = found_ores
                if len(found_ores) >= 4:
                    self.ores_discovered = True
                    self.get_logger().info(f'Discovered all 4 conveyor ores: {self.ore_sequence}')

        # Scan for ore_package if not yet picked
        if not self.package_picked:
            try:
                tp = self.tf_buffer.lookup_transform(base_frame, 'ore_package', Time())
                self.package_coords = (
                    tp.transform.translation.x,
                    tp.transform.translation.y,
                    tp.transform.translation.z
                )
            except Exception:
                pass


    def control_loop(self):
        '''
        Description:    Periodic control loop running at 50 Hz.
        '''
        try:
            self._execute_control_loop()
        except Exception as e:
            self.get_logger().error(f'Unexpected error in control_loop: {e}')
            self.get_logger().error(traceback.format_exc())
            if self.state in ('WAIT_FEEDBACK', 'SWITCH_TO_JOINT'):
                self.publish_zero_twist()
            else:
                self.publish_zero_joint()


    def _execute_control_loop(self):
        '''
        Description:    Executes state machine transitions and trajectory execution.
        '''
        now = self.get_clock().now()

        # Automatic unlock & back-off recovery from protective stop if tripped (codes 20-29 only)
        if self.arm_status is not None and 20 <= self.arm_status <= 29:
            since_unlock = (now - self.last_unlock_time).nanoseconds / 1e9 if self.last_unlock_time else 999.0
            if not self.unlock_in_progress and since_unlock >= 0.8:
                self.get_logger().warn(f'Protective stop detected (code {self.arm_status}). Requesting automatic unlock...')
                self.unlock_in_progress = True
                self.last_unlock_time = now
                self.unlock_protective_stop()
            if self.state in ('WAIT_FEEDBACK', 'SWITCH_TO_JOINT'):
                self.publish_zero_twist()
            elif self.arm_status == 22 and self.tcp_pose is not None:
                px, py, pz = self.tcp_pose
                self.move_cartesian_joint((px, py, pz + 0.05), vz_override=+0.05)
            else:
                self.publish_zero_joint()
            return
        elif self.last_unlock_time is not None and self.arm_status is not None and self.arm_status < 20:
            self.last_unlock_time = None

        self.scan_tf_targets()

        # ----------------- 1. INITIALIZATION & DIRECT UNFOLDING -----------------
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
                self.unfold_start_time = now
                self.get_logger().info('Joint controller active. Unfolding directly toward conveyor...')
                self.state = 'UNFOLDING'
                self.publish_zero_joint()
            return

        elif self.state == 'UNFOLDING':
            elapsed_unfold = (now - self.unfold_start_time).nanoseconds / 1e9 if self.unfold_start_time else 0.0
            if self.ores_discovered or (elapsed_unfold >= 2.0 and len(self.ore_sequence) >= 1):
                self.ores_discovered = True
                if not self.sequence_optimized:
                    self.optimize_ore_sequence()
                    self.sequence_optimized = True
                self.get_logger().info('Initial ore targets ready. Launching direct first pick!')
                target_name = self.ore_sequence[self.current_ore_idx]
                if target_name in self.ore_locations:
                    self.target_ore_coords = self.ore_locations[target_name]
                    ox, oy, oz = self.target_ore_coords
                    self.get_logger().info(f'Target {target_name} found at {self.target_ore_coords}. Approaching directly!')
                    wps = self.compute_swing_waypoints(self.joint_angles, (ox, oy, oz + 0.0500), _SEED_CONVEYOR)
                    self.start_joint_path(wps, next_state='DESCEND_GRASP', stop_tol=0.028, dq_tol=0.16)
                    self.follow_joint_path()
                    return
                self.state = 'SELECT_TARGET'
                return

            v_des = [max(-MAX_JOINT_VEL, min(MAX_JOINT_VEL, (pre_conveyor_q[i] - self.joint_angles[i]) * 2.5)) for i in range(6)]
            self.publish_joint_vel(v_des)
            return

        # ----------------- 2. TARGET SELECTION -----------------
        elif self.state == 'SELECT_TARGET':
            all_ores_done = (len(self.ore_sequence) >= 4 and self.current_ore_idx >= len(self.ore_sequence))
            if all_ores_done and self.package_dropped:
                self.get_logger().info('*** ALL 4 ORES AND ORE PACKAGE COMPLETED! ***')
                self.publish_zero_joint()
                self.state = 'FINISHED'
                return

            if (self.package_coords is not None) and (not self.package_picked):
                px, py, pz = self.package_coords
                safe_px = min(px, 0.6500)
                self.get_logger().info(f'Ore package detected at {self.package_coords}. Prioritizing package pick!')
                wps = self.compute_swing_waypoints(self.joint_angles, (safe_px, py, pz + 0.0650), _SEED_EBOT, via_z=0.34, check_ebot=True)
                self.start_joint_path(wps, next_state='DESCEND_GRASP_PKG', stop_tol=0.025, dq_tol=0.14)
                return

            if self.current_ore_idx < len(self.ore_sequence):
                target_name = self.ore_sequence[self.current_ore_idx]
                if target_name in self.ore_locations:
                    self.target_ore_coords = self.ore_locations[target_name]
                    ox, oy, oz = self.target_ore_coords
                    self.get_logger().info(f'Target {target_name} found at {self.target_ore_coords}. Approaching directly!')
                    wps = self.compute_swing_waypoints(self.joint_angles, (ox, oy, oz + 0.0550), _SEED_CONVEYOR, keep_seed_pan=True)
                    self.start_joint_path(wps, next_state='DESCEND_GRASP', stop_tol=0.026, dq_tol=0.15)
                else:
                    self.publish_zero_joint()
                return

            self.publish_zero_joint()
            return

        # ----------------- 3. CONVEYOR ORE PICK & PLACE -----------------
        elif self.state == 'DESCEND_GRASP':
            self.set_magnet(True)
            ox, oy, oz = self.target_ore_coords
            grasp_pos = (ox, oy, oz - 0.003)
            dist = self.move_cartesian_joint(grasp_pos, vz_override=None, kp_z=2.6, min_vz=0.025, max_vz=0.12)

            if self.force_magnitude >= 2.0 or self.tcp_pose[2] <= (oz - 0.002) or dist < 0.003:
                self.publish_zero_joint()
                self.timer_action_start = now
                self.state = 'SEAL_MAGNET'
                self.get_logger().info(f'Grasp contact made for {self.ore_sequence[self.current_ore_idx]} (Force: {self.force_magnitude:.2f} N). Sealing...')
            return

        elif self.state == 'SEAL_MAGNET':
            self.publish_zero_joint()
            elapsed = (now - self.timer_action_start).nanoseconds / 1e9
            if elapsed >= 0.06:
                target_name = self.ore_sequence[self.current_ore_idx]
                ore_type = target_name.split('_')[0]
                base_drop = container_drops[ore_type]
                k = self.drop_counts[ore_type]
                x_offset = -0.035 if k == 0 else (+0.035 if k == 1 else 0.0)
                drop_pos = (base_drop[0] + x_offset, base_drop[1], base_drop[2])
                ox, oy, oz = self.target_ore_coords
                lift_pos = (ox, oy, oz + 0.0950)
                # Always swing conveyor -> container via -X (_SEED_CONTAINER) so arm never crosses +X eBot deck
                wps = self.compute_swing_waypoints(
                    self.joint_angles, drop_pos, _SEED_CONTAINER, lift_xyz=lift_pos, keep_seed_pan=True
                )
                self.start_joint_path(wps, next_state='RELEASE_HOLD', stop_tol=0.030, dq_tol=0.14)
                self.get_logger().info(f'Magnet sealed with {target_name}! Swinging to {ore_type} container...')
            return

        elif self.state == 'RELEASE_HOLD':
            self.publish_zero_joint()
            self.set_magnet(False)
            elapsed = (now - self.timer_action_start).nanoseconds / 1e9
            if elapsed >= 0.04:
                target_name = self.ore_sequence[self.current_ore_idx]
                ore_type = target_name.split('_')[0]
                self.drop_counts[ore_type] += 1
                self.current_ore_idx += 1
                self.get_logger().info(f'Ore settled in {ore_type} container.')

                if (self.package_coords is not None) and (not self.package_picked):
                    px, py, pz = self.package_coords
                    safe_px = min(px, 0.6500)
                    self.get_logger().info('Ore package is waiting on eBot! Swinging directly to eBot deck...')
                    wps = self.compute_swing_waypoints(
                        self.joint_angles, (safe_px, py, pz + 0.0650), _SEED_EBOT, via_z=0.34, check_ebot=True
                    )
                    self.start_joint_path(wps, next_state='DESCEND_GRASP_PKG', stop_tol=0.025, dq_tol=0.14)
                    return

                if self.current_ore_idx >= len(self.ore_sequence):
                    if self.package_dropped:
                        self.get_logger().info('*** ALL 4 ORES AND ORE PACKAGE COMPLETED! ***')
                        self.publish_zero_joint()
                        self.state = 'FINISHED'
                    else:
                        self.state = 'SELECT_TARGET'
                    return

                next_name = self.ore_sequence[self.current_ore_idx]
                if next_name in self.ore_locations:
                    self.target_ore_coords = self.ore_locations[next_name]
                    next_ox, next_oy, next_oz = self.target_ore_coords
                    wps = self.compute_swing_waypoints(
                        self.joint_angles, (next_ox, next_oy, next_oz + 0.0550), _SEED_CONVEYOR, keep_seed_pan=True
                    )
                    self.start_joint_path(wps, next_state='DESCEND_GRASP', stop_tol=0.026, dq_tol=0.15)
                else:
                    self.state = 'SELECT_TARGET'
            return

        # ----------------- 4. ORE PACKAGE PICK & PLACE -----------------
        elif self.state == 'DESCEND_GRASP_PKG':
            self.set_magnet(True)
            px, py, pz = self.package_coords
            safe_px = min(px, 0.6500)
            grasp_pos = (safe_px, py, pz - 0.004)
            dist = self.move_cartesian_joint(grasp_pos, vz_override=None, kp_z=2.6, min_vz=0.025, max_vz=0.12)

            if self.force_magnitude >= 2.0 or self.tcp_pose[2] <= (pz - 0.002) or dist < 0.003:
                self.publish_zero_joint()
                self.timer_action_start = now
                self.state = 'SEAL_MAGNET_PKG'
                self.get_logger().info(f'Grasp contact made for ore_package (Force: {self.force_magnitude:.2f} N). Sealing...')
            return

        elif self.state == 'SEAL_MAGNET_PKG':
            self.publish_zero_joint()
            elapsed = (now - self.timer_action_start).nanoseconds / 1e9
            if elapsed >= 0.06:
                self.package_picked = True
                self.state = 'LIFT_CLEAR_PKG'
                self.get_logger().info('Magnet sealed with ore_package! Lifting off eBot deck...')
            return

        elif self.state == 'LIFT_CLEAR_PKG':
            px, py, pz = self.package_coords
            safe_px = min(px, 0.6500)
            clear_pos = (safe_px, py, pz + 0.0650)
            dist = self.move_cartesian_joint(clear_pos, vz_override=+0.14)

            if not self.package_signal_sent:
                if self.tcp_pose[2] >= (pz + 0.0200) or self.force_magnitude >= 2.0:
                    self.package_signal_sent = True
                    sig_msg = Bool()
                    sig_msg.data = True
                    self.lifted_pub.publish(sig_msg)
                    self.get_logger().info('*** PACKAGE LIFTED OFF EBOT DECK! Published /package_lifted = True. ***')

            if dist < 0.020 or self.tcp_pose[2] >= (pz + 0.0450):
                if not self.package_signal_sent:
                    self.package_signal_sent = True
                    sig_msg = Bool()
                    sig_msg.data = True
                    self.lifted_pub.publish(sig_msg)
                    self.get_logger().info('*** PACKAGE LIFTED OFF EBOT DECK! Published /package_lifted = True. ***')

                wps = self.compute_swing_waypoints(
                    self.joint_angles,
                    hopper_drop,
                    _SEED_HOPPER,
                    target_axis=hopper_tilt_axis,
                    via_r=0.42,
                    via_z=0.35,
                    check_ebot=True,
                    keep_seed_pan=True,
                )
                self.start_joint_path(wps, next_state='RELEASE_HOPPER', stop_tol=0.028, dq_tol=0.14)
                self.get_logger().info('Package cleared eBot deck. Swinging into hopper cavity...')
            return

        elif self.state == 'RELEASE_HOPPER':
            self.publish_zero_joint()
            self.set_magnet(False)
            elapsed = (now - self.timer_action_start).nanoseconds / 1e9
            if elapsed >= 0.04:
                self.package_dropped = True
                self.get_logger().info('*** ORE PACKAGE DROPPED SAFELY IN ORE CRUSHER HOPPER! ***')
                if self.current_ore_idx < len(self.ore_sequence):
                    next_name = self.ore_sequence[self.current_ore_idx]
                    if next_name in self.ore_locations:
                        self.target_ore_coords = self.ore_locations[next_name]
                        next_ox, next_oy, next_oz = self.target_ore_coords
                        wps = self.compute_swing_waypoints(
                            self.joint_angles,
                            (next_ox, next_oy, next_oz + 0.0550),
                            _SEED_CONVEYOR,
                            via_z=0.34,
                            keep_seed_pan=True,
                        )
                        self.start_joint_path(wps, next_state='DESCEND_GRASP', stop_tol=0.026, dq_tol=0.15)
                    else:
                        self.state = 'SELECT_TARGET'
                else:
                    self.get_logger().info('*** ALL 4 ORES AND ORE PACKAGE COMPLETED! ***')
                    self.state = 'FINISHED'
            return

        # ----------------- 5. CONTINUOUS JOINT-SPACE EXECUTION -----------------
        elif self.state == 'FOLLOW_JOINT_PATH':
            self.follow_joint_path()
            return

        elif self.state == 'FOLLOW_BLENDED_PATH':
            self.follow_blended_path()
            return

        # ----------------- 6. FINISH & HOME -----------------
        elif self.state == 'FINISHED':
            self.publish_zero_joint()


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function initializing and running the Task 3A manipulation node.
    '''
    rclpy.init(args=sys.argv)
    node = Task3AManipulation()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            try:
                node.publish_zero_twist()
                node.publish_zero_joint()
            except Exception:
                pass
            node.destroy_node()
            try:
                rclpy.shutdown()
            except Exception:
                pass


if __name__ == '__main__':
    main()
