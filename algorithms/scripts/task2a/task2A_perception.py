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
# Filename:		    task2A_perception.py
# Nodes:		    Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info ]

import rclpy
import sys
import cv2
import math
import tf2_ros
import numpy as np
from rclpy.node import Node
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped, PointStamped
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point
from rclpy.time import Time

color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'
base_frame = 'base_link'


class Task2APerception(Node):
    def __init__(self):
        super().__init__(
            'task2a_perception',
            parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)]
        )

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)

        self.timer = self.create_timer(0.1, self.process_image)

        self.cv_image = None
        self.depth_image = None
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.camera_frame = None

        # Persistent ore tracking:
        # name -> {'type': str, 'pos_2d': (x, y), 'bbox': (bx, by, bw, bh), 'base_pos': (x, y, z), 'last_seen': float, 'active': bool}
        self.tracked_ores = {}
        self.tracking_initialized = False
        self.start_time = None

        self.get_logger().info('Task 2A Perception node initialized.')

    def depthimagecb(self, data):
        depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        if depth.dtype == np.uint16:
            self.depth_image = depth.astype(np.float32) / 1000.0
        else:
            self.depth_image = depth.astype(np.float32)

    def colorimagecb(self, data):
        self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')

    def caminfocb(self, data):
        self.fx = data.k[0]
        self.fy = data.k[4]
        self.cx = data.k[2]
        self.cy = data.k[5]
        self.camera_frame = data.header.frame_id if data.header.frame_id else 'camera_color_optical_frame'

    def detect_raw_ores(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        colour_ranges = {
            'azurite_ore':   (np.array([100, 100,  40]), np.array([120, 255, 255])),
            'malachite_ore': (np.array([ 68, 100, 100]), np.array([ 82, 255, 255])),
            'vanadinite_ore':(np.array([  5, 180, 120]), np.array([ 30, 255, 255]))
        }
        kernel = np.ones((5, 5), np.uint8)
        raw_detections = {'azurite_ore': [], 'malachite_ore': [], 'vanadinite_ore': []}

        for ore_type, (lower, upper) in colour_ranges.items():
            mask = cv2.inRange(hsv, lower, upper)

            # Strictly restrict to conveyor belt ROI
            conveyor_mask = np.zeros_like(mask)
            conveyor_mask[180:460, 465:610] = 255
            mask = cv2.bitwise_and(mask, conveyor_mask)

            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if 100 <= area <= 2500:
                    M = cv2.moments(contour)
                    if M['m00'] > 0:
                        cX = int(M['m10'] / M['m00'])
                        cY = int(M['m01'] / M['m00'])
                        bx, by, bw, bh = cv2.boundingRect(contour)
                        raw_detections[ore_type].append((cX, cY, (bx, by, bw, bh)))

        return raw_detections

    def deproject_pixel(self, cX, cY, cam_to_base, target_cam_frame, now):
        h, w = self.depth_image.shape
        if cY < 0 or cY >= h or cX < 0 or cX >= w:
            return None

        y0 = max(0, cY - 4)
        y1 = min(h, cY + 5)
        x0 = max(0, cX - 4)
        x1 = min(w, cX + 5)

        patch = self.depth_image[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 5.0)]
        if len(valid) == 0:
            return None

        z_cam = float(np.median(valid))
        x_cam = (cX - self.cx) * z_cam / self.fx
        y_cam = (cY - self.cy) * z_cam / self.fy

        pt_cam = PointStamped()
        pt_cam.header.frame_id = target_cam_frame
        pt_cam.header.stamp = now.to_msg()
        pt_cam.point.x = x_cam
        pt_cam.point.y = y_cam
        pt_cam.point.z = z_cam

        pt_base = do_transform_point(pt_cam, cam_to_base)
        return (pt_base.point.x, pt_base.point.y, pt_base.point.z)

    def process_image(self):
        if self.cv_image is None or self.depth_image is None or self.fx is None:
            return

        now = self.get_clock().now()
        now_sec = now.nanoseconds / 1e9
        if now_sec < 0.1:
            return
        if self.start_time is None:
            self.start_time = now_sec

        target_cam_frame = self.camera_frame if self.camera_frame else 'camera_color_optical_frame'
        try:
            cam_to_base = self.tf_buffer.lookup_transform(
                base_frame, target_cam_frame, Time(), rclpy.duration.Duration(seconds=0.2)
            )
        except Exception:
            return

        display_image = self.cv_image.copy()
        raw_detections = self.detect_raw_ores(display_image)
        total_detected = sum(len(dets) for dets in raw_detections.values())

        # 1. Initialization phase: register initial ore layout once 4 ores are visible (or after 2.5s)
        if not self.tracking_initialized:
            if total_detected >= 4 or (now_sec - self.start_time) > 2.5:
                self.tracked_ores = {}
                for ore_type, dets in raw_detections.items():
                    # Sort contours along Y (top to bottom on conveyor)
                    dets.sort(key=lambda d: d[1])
                    for idx, (cX, cY, bbox) in enumerate(dets, start=1):
                        ore_name = f'{ore_type}_{idx}'
                        base_pos = self.deproject_pixel(cX, cY, cam_to_base, target_cam_frame, now)
                        self.tracked_ores[ore_name] = {
                            'type': ore_type,
                            'pos_2d': (cX, cY),
                            'bbox': bbox,
                            'base_pos': base_pos,
                            'last_seen': now_sec,
                            'active': True
                        }
                self.tracking_initialized = True
                self.get_logger().info(f'Initialized persistent ore tracking for {len(self.tracked_ores)} ores: {list(self.tracked_ores.keys())}')
            else:
                return

        # 2. Tracking & Association phase: match incoming contours to persistent tracked ores
        for ore_name, ore_data in self.tracked_ores.items():
            if not ore_data['active']:
                continue

            ore_type = ore_data['type']
            candidates = raw_detections.get(ore_type, [])
            if not candidates:
                continue

            last_x, last_y = ore_data['pos_2d']
            best_cand = None
            best_dist = 60.0  # max association distance in pixels

            for cand in candidates:
                cX, cY, bbox = cand
                d = math.hypot(cX - last_x, cY - last_y)
                if d < best_dist:
                    best_dist = d
                    best_cand = cand

            if best_cand is not None:
                ore_data['pos_2d'] = (best_cand[0], best_cand[1])
                ore_data['bbox'] = best_cand[2]
                ore_data['last_seen'] = now_sec
                # Update 3D position
                pos = self.deproject_pixel(best_cand[0], best_cand[1], cam_to_base, target_cam_frame, now)
                if pos is not None:
                    ore_data['base_pos'] = pos

        # 3. Publish TF transforms for all detected ores continuously
        transforms_to_send = []
        for ore_name, ore_data in self.tracked_ores.items():
            if ore_data['base_pos'] is None:
                continue

            bx, by, bz = ore_data['base_pos']
            t = TransformStamped()
            t.header.stamp = now.to_msg()
            t.header.frame_id = base_frame
            t.child_frame_id = ore_name
            t.transform.translation.x = bx
            t.transform.translation.y = by
            t.transform.translation.z = bz
            t.transform.rotation.w = 1.0
            transforms_to_send.append(t)

            # Draw visual feedback if 2D bbox available
            if ore_data.get('bbox'):
                x, y, w, h = ore_data['bbox']
                cv2.rectangle(display_image, (x, y), (x + w, y + h), (255, 255, 255), 2)
                cv2.circle(display_image, ore_data['pos_2d'], 4, (0, 255, 255), -1)
                cv2.putText(display_image, ore_name, (x, max(15, y - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        if transforms_to_send:
            self.br.sendTransform(transforms_to_send)

        cv2.imwrite('SC#3124_task1A_detection.png', display_image)


def main():
    rclpy.init(args=sys.argv)
    node = Task2APerception()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
