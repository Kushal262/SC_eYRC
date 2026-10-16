#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script implements Task 2A Perception of StrataCobot (SC) Theme (eYRC 2026-27).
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
# Filename:         task2A_perception.py
# Functions:
#                   detect_ores, main
# Nodes:            Publishing Topics  - [ /tf, /detected_ores ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw, /camera/camera/aligned_depth_to_color/image_raw, /camera/camera/color/camera_info ]


################### IMPORT MODULES #######################

import rclpy
import sys
import cv2
import math
import json
import tf2_ros
import numpy as np
from rclpy.node import Node
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped, PointStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_geometry_msgs import do_transform_point
from rclpy.time import Time


##################### TASK CONSTANTS #######################

# The three mineral ore types spawned on the conveyor
ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

# RealSense camera topics
color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

# The parent reference frame for all ore transforms
base_frame = 'base_link'


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Description:    Detects mineral ores in a BGR image frame by colour segmentation
                    and returns centroid pixel coordinates and ore types.

    Args:
        image                   (numpy.ndarray): Input BGR colour image from camera

    Returns:
        center_ore_list         (list):          List of (cX, cY) pixel centroids
        ore_type_list           (list):          List of corresponding ore type strings
    '''

    center_ore_list = []
    ore_type_list = []

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # HSV colour bounds tuned from simulation camera frames
    colour_ranges = {
        'azurite_ore':    (np.array([100, 150,  50]), np.array([130, 255, 255])),
        'malachite_ore':  (np.array([ 35, 150,  80]), np.array([ 90, 255, 255])),
        'vanadinite_ore': (np.array([  0, 180, 100]), np.array([ 20, 255, 255])),
    }

    kernel = np.ones((5, 5), np.uint8)
    min_area = 50
    max_area = 5000

    ore_draw_colours = {
        'azurite_ore':    (255,  80,   0),   # Blue
        'malachite_ore':  (  0, 210,   0),   # Green
        'vanadinite_ore': (  0,  50, 255),   # Orange
    }

    height, width, _ = image.shape

    for ore_type, (lower, upper) in colour_ranges.items():
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Mask out background terrain outside the conveyor belt
        mask[:, 0 : int(width * 0.35)] = 0

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue

            moments = cv2.moments(contour)
            if moments['m00'] == 0:
                continue

            cX = int(moments['m10'] / moments['m00'])
            cY = int(moments['m01'] / moments['m00'])

            # Ignore bottom strip where bins/floor border resides
            if cY > 390:
                continue

            draw_colour = ore_draw_colours[ore_type]
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(image, (x, y), (x + w, y + h), draw_colour, 2)
            cv2.circle(image, (cX, cY), 5, draw_colour, -1)
            cv2.putText(image, ore_type, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, draw_colour, 1)

            center_ore_list.append((cX, cY))
            ore_type_list.append(ore_type)

    return center_ore_list, ore_type_list


##################### CLASS DEFINITION #######################

class Task2APerception(Node):
    '''
    ___CLASS___

    Description:    Node that detects ores on the conveyor from the mast camera,
                    computes their 3D positions in base_link, and continuously
                    broadcasts TF transforms on /tf.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class Task2APerception
        '''

        super().__init__(
            'task2a_perception_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(
            Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(
            Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(
            CameraInfo, camera_info_topic, self.caminfocb, 10)

        ############ Topic PUBLISHERS ############

        self.ores_pub = self.create_publisher(String, '/detected_ores', 10)

        ############ Constructor VARIABLES/OBJECTS ############

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)

        image_processing_rate = 0.1     # 10 Hz rate
        self.timer = self.create_timer(image_processing_rate, self.process_image)

        self.cv_image = None
        self.depth_image = None
        self.fx = None
        self.fy = None
        self.cx_cam = None
        self.cy_cam = None
        self.camera_frame = None

        # Spatial memory to ensure ore IDs (_1, _2) remain permanent & consistent
        self.ore_memory = {
            'azurite_ore': {},
            'malachite_ore': {},
            'vanadinite_ore': {}
        }

        # Stored persistent transforms to publish continuously
        self.active_transforms = {}


    def depthimagecb(self, data):
        '''
        Description:    Callback function for the depth image topic.

        Args:
            data        (Image): Aligned depth image in metres (32FC1)

        Returns:
        '''

        depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        self.depth_image = np.where(np.isfinite(depth) & (depth > 0.0), depth, 0.0)


    def colorimagecb(self, data):
        '''
        Description:    Callback function for the colour camera topic.

        Args:
            data        (Image): BGR colour image from camera

        Returns:
        '''

        self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')


    def caminfocb(self, data):
        '''
        Description:    Callback function for the camera calibration topic.

        Args:
            data        (CameraInfo): Camera intrinsic parameters

        Returns:
        '''

        self.fx = data.k[0]
        self.fy = data.k[4]
        self.cx_cam = data.k[2]
        self.cy_cam = data.k[5]
        self.camera_frame = data.header.frame_id


    def process_image(self):
        '''
        Description:    Timer callback executing ore detection, depth sampling,
                        3D deprojection, spatial filtering, and TF broadcasting on /tf.

        Args:
        Returns:
        '''

        if (self.cv_image is None or self.depth_image is None or
                self.fx is None or self.camera_frame is None):
            return

        display_image = self.cv_image.copy()
        center_ore_list, ore_type_list = detect_ores(display_image)

        # Lookup transform from camera optical frame to base_link
        try:
            cam_to_base = self.tf_buffer.lookup_transform(
                base_frame, self.camera_frame, Time(), rclpy.duration.Duration(seconds=0.5))
        except Exception as e:
            self.get_logger().warn(f'TF lookup camera->base_link failed: {e}')
            return

        used_ids = set()
        detected_ore_records = []

        for (cX, cY), ore_type in zip(center_ore_list, ore_type_list):
            # Sample depth from a 9x9 kernel around the centroid
            half = 4
            h, w = self.depth_image.shape
            y_lo = max(0, cY - half)
            y_hi = min(h, cY + half + 1)
            x_lo = max(0, cX - half)
            x_hi = min(w, cX + half + 1)

            patch = self.depth_image[y_lo:y_hi, x_lo:x_hi]
            valid = patch[patch > 0.0]
            if len(valid) == 0:
                continue
            Z = float(np.median(valid))

            # Deproject pixel coordinates to 3D in camera frame
            X_cam = (cX - self.cx_cam) * Z / self.fx
            Y_cam = (cY - self.cy_cam) * Z / self.fy
            Z_cam = Z

            # Transform point into base_link frame
            pt_cam = PointStamped()
            pt_cam.header.frame_id = self.camera_frame
            pt_cam.header.stamp = self.get_clock().now().to_msg()
            pt_cam.point.x = X_cam
            pt_cam.point.y = Y_cam
            pt_cam.point.z = Z_cam

            pt_base = do_transform_point(pt_cam, cam_to_base)
            bx = pt_base.point.x
            by = pt_base.point.y
            bz = pt_base.point.z

            # Spatial gate: ore MUST be on the conveyor belt surface in base_link
            if not (-0.60 <= bx <= 0.20 and -0.90 <= by <= -0.50 and -0.15 <= bz <= 0.05):
                continue

            stable_id = None
            best_dist = 80.0    # pixel threshold for correspondence

            # Match with previously observed positions
            for existing_id, (old_cX, old_cY) in self.ore_memory[ore_type].items():
                if existing_id in used_ids:
                    continue
                dist = math.hypot(cX - old_cX, cY - old_cY)
                if dist < best_dist:
                    stable_id = existing_id
                    best_dist = dist

            if stable_id is None:
                # Assign lowest available sequential ID starting from 1
                for idx in range(1, 10):
                    candidate_id = f'{ore_type}_{idx}'
                    if (candidate_id not in self.ore_memory[ore_type] and
                            candidate_id not in used_ids):
                        stable_id = candidate_id
                        break

            used_ids.add(stable_id)
            self.ore_memory[ore_type][stable_id] = (cX, cY)

            # Build TransformStamped message for /tf
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = base_frame
            t.child_frame_id = stable_id
            t.transform.translation.x = bx
            t.transform.translation.y = by
            t.transform.translation.z = bz
            t.transform.rotation.w = 1.0

            if stable_id not in self.active_transforms:
                self.get_logger().info(
                    f'Discovered {stable_id} ({ore_type}) at base_link: ({bx:.3f}, {by:.3f}, {bz:.3f})')

            self.active_transforms[stable_id] = t

            detected_ore_records.append({
                'name': stable_id,
                'type': ore_type,
                'x': bx,
                'y': by,
                'z': bz
            })

        # Broadcast active transforms on /tf with current timestamp
        now_msg = self.get_clock().now().to_msg()
        transforms_to_send = []
        for name, t in self.active_transforms.items():
            t.header.stamp = now_msg
            transforms_to_send.append(t)

        if transforms_to_send:
            self.br.sendTransform(transforms_to_send)

        # Publish detected ore list summary for coordination
        if detected_ore_records:
            msg = String()
            msg.data = json.dumps(detected_ore_records)
            self.ores_pub.publish(msg)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function initializing the ROS 2 node and executor spin.
    '''

    rclpy.init(args=sys.argv)
    node = Task2APerception()
    node.get_logger().info('Task 2A Perception Node initialized.')

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
