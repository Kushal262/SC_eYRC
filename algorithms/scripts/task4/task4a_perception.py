#!/usr/bin/env python3
"""
Task 4A Perception Node (Real Hardware & Simulation Compatible)
Detects the 6 ores (2 azurite, 2 malachite, 2 vanadinite), estimates 3D positions
using aligned depth + camera_info, transforms them to base_link, and continuously
publishes smoothed tf2 transforms.
"""

import math
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped, TransformStamped
import tf2_ros
from tf2_geometry_msgs import do_transform_point


# ================= TUNABLE PARAMETERS (EDIT THESE IN LAB) =================

# 1. HSV Colour Ranges: [Hue (0-179), Saturation (0-255), Value (0-255)]
#    Tune these on real lab frames using hsv_tuner.py!
COLOUR_RANGES = {
    'azurite_ore': [
        (np.array([100, 120, 50]), np.array([130, 255, 255])),   # Blue
    ],
    'malachite_ore': [
        (np.array([35, 100, 60]), np.array([90, 255, 255])),     # Green
    ],
    'vanadinite_ore': [
        (np.array([0, 90, 80]), np.array([25, 255, 255])),       # Orange-Red (low Hue)
        # Uncomment below if red/orange wraps around 170-179 under lab lights:
        # (np.array([170, 90, 80]), np.array([179, 255, 255])),
    ],
}

# 2. Blob Size & Noise Cleanup
MIN_AREA = 60           # Increase if small coloured specks/tape get detected
MAX_AREA = 6000         # Decrease if large coloured background objects get detected
KERNEL_SIZE = 5         # Morphology brush size (3 or 5)

# 3. Region of Interest (ROI) as image fractions (0.0 to 1.0)
#    Use this to crop out background clutter (tape, cables, floor, edges)
ROI_X_MIN = 0.0         # e.g., 0.30 ignores left 30% of image
ROI_X_MAX = 1.0         # e.g., 0.95 ignores right 5% of image
ROI_Y_MIN = 0.0         # e.g., 0.05 ignores top 5% of image
ROI_Y_MAX = 1.0         # e.g., 0.85 ignores bottom 15% of image

# 4. Lighting Normalization (keep False while copying raw hsv_tuner.py values;
#    try True if strong shadows/glare across the arena cause missed ores)
USE_CLAHE = False
CLAHE_CLIP_LIMIT = 2.0

# 5. Depth Noise Filtering & Smoothing
DEPTH_PATCH_HALF = 5    # 5 -> 11x11 pixel box around center for median depth
MIN_DEPTH_M = 0.15      # Ignore depths closer than 15 cm
MAX_DEPTH_M = 3.00      # Ignore depths farther than 3.0 m
EMA_ALPHA = 0.25        # 0.25 = smooth & steady (lower = steadier, higher = faster)

# 6. Tracking & Timing
MAX_MATCH_DIST_PX = 80.0
PROCESS_PERIOD = 0.1    # Run & publish TF at 10 Hz
BASE_FRAME = 'base_link'

# ==========================================================================

ORE_DRAW_COLOURS = {
    'azurite_ore':    (255, 100, 0),
    'malachite_ore':  (0, 220, 0),
    'vanadinite_ore': (0, 80, 255),
}


class Task4a(Node):
    def __init__(self):
        super().__init__('task4a_perception')

        self.bridge = CvBridge()
        self.cv_image = None
        self.depth_image = None
        self.fx = self.fy = self.cx = self.cy = None
        self.camera_frame = None

        # Memory for keeping _1 and _2 IDs consistent and positions smoothed
        self.ore_memory = {ore: {} for ore in COLOUR_RANGES}
        self.ore_positions = {}

        # Subscribers (qos_profile_sensor_data works with both RealSense & Gazebo)
        self.color_sub = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.color_img,
            qos_profile_sensor_data,
        )
        self.depth_sub = self.create_subscription(
            Image,
            '/camera/camera/aligned_depth_to_color/image_raw',
            self.depth_img,
            qos_profile_sensor_data,
        )
        self.info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera/color/camera_info',
            self.camera_info,
            qos_profile_sensor_data,
        )

        # Debug image publisher (view /task4a/debug_image in RViz without needing cv2.imshow)
        self.debug_pub = self.create_publisher(Image, '/task4a/debug_image', 10)

        # TF2 Listener (camera -> base_link) & Broadcaster (base_link -> ores)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # Initialize CLAHE once if enabled
        self.clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=(8, 8))

        self.timer = self.create_timer(PROCESS_PERIOD, self.process)
        self.waiting_logged = False
        self.get_logger().info('Task4a perception node started. Waiting for camera streams...')

    def color_img(self, msg):
        self.cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def depth_img(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        if depth.dtype == np.uint16:
            # Real RealSense sends uint16 in millimetres -> convert to metres
            depth = depth.astype(np.float32) / 1000.0
        else:
            depth = depth.astype(np.float32)

        # Replace NaN / inf / negative values with 0.0 so median ignores them
        self.depth_image = np.where(np.isfinite(depth) & (depth > 0.0), depth, 0.0)

    def camera_info(self, msg):
        self.fx = msg.k[0]
        self.cx = msg.k[2]
        self.fy = msg.k[4]
        self.cy = msg.k[5]
        if msg.header.frame_id:
            self.camera_frame = msg.header.frame_id

    def preprocess_hsv(self, bgr_image):
        if USE_CLAHE:
            lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = self.clahe.apply(l_ch)
            bgr_image = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

    def detection(self, image):
        hsv = self.preprocess_hsv(image)
        img_h, img_w = hsv.shape[:2]

        # Build ROI mask once
        roi_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        x0 = max(0, int(img_w * ROI_X_MIN))
        x1 = min(img_w, int(img_w * ROI_X_MAX))
        y0 = max(0, int(img_h * ROI_Y_MIN))
        y1 = min(img_h, int(img_h * ROI_Y_MAX))
        roi_mask[y0:y1, x0:x1] = 255

        kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
        detected_by_type = {}

        for ore_type, ranges in COLOUR_RANGES.items():
            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            for lower, upper in ranges:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

            mask = cv2.bitwise_and(mask, roi_mask)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            candidates = []
            for shape in shapes:
                area = cv2.contourArea(shape)
                if area < MIN_AREA or area > MAX_AREA:
                    continue

                x, y, w, h = cv2.boundingRect(shape)
                cX = x + w // 2
                cY = y + h // 2
                candidates.append((area, cX, cY, (x, y, w, h)))

            # Keep at most the 2 largest valid blobs of this ore colour
            candidates.sort(key=lambda item: item[0], reverse=True)
            detected_by_type[ore_type] = candidates[:2]

        return detected_by_type

    def assign_stable_id(self, ore_type, cX, cY, used_ids):
        best_id = None
        best_dist = MAX_MATCH_DIST_PX

        for existing_id, (old_x, old_y) in self.ore_memory[ore_type].items():
            if existing_id in used_ids:
                continue
            dist = math.hypot(cX - old_x, cY - old_y)
            if dist < best_dist:
                best_dist = dist
                best_id = existing_id

        if best_id is None:
            for idx in (1, 2):
                candidate_id = f'{ore_type}_{idx}'
                if candidate_id not in used_ids:
                    best_id = candidate_id
                    break

        if best_id is not None:
            used_ids.add(best_id)
            self.ore_memory[ore_type][best_id] = (cX, cY)

        return best_id

    def get_3d_in_base(self, cX, cY, cam_to_base, now_msg):
        h, w = self.depth_image.shape
        y0 = max(0, cY - DEPTH_PATCH_HALF)
        y1 = min(h, cY + DEPTH_PATCH_HALF + 1)
        x0 = max(0, cX - DEPTH_PATCH_HALF)
        x1 = min(w, cX + DEPTH_PATCH_HALF + 1)

        patch = self.depth_image[y0:y1, x0:x1]
        valid = patch[(patch >= MIN_DEPTH_M) & (patch <= MAX_DEPTH_M)]
        if len(valid) == 0:
            return None

        Z_cam = float(np.median(valid))
        X_cam = (cX - self.cx) * Z_cam / self.fx
        Y_cam = (cY - self.cy) * Z_cam / self.fy

        pt_cam = PointStamped()
        pt_cam.header.frame_id = self.camera_frame
        pt_cam.header.stamp = now_msg
        pt_cam.point.x = X_cam
        pt_cam.point.y = Y_cam
        pt_cam.point.z = Z_cam

        pt_base = do_transform_point(pt_cam, cam_to_base)
        return (pt_base.point.x, pt_base.point.y, pt_base.point.z)

    def process(self):
        if (
            self.cv_image is None
            or self.depth_image is None
            or self.fx is None
            or self.camera_frame is None
        ):
            if not self.waiting_logged:
                self.get_logger().info('Waiting for colour, depth, and camera_info...')
                self.waiting_logged = True
            return

        if self.waiting_logged:
            self.get_logger().info('All camera feeds active! Detecting ores...')
            self.waiting_logged = False

        try:
            cam_to_base = self.tf_buffer.lookup_transform(
                BASE_FRAME,
                self.camera_frame,
                Time(),
                Duration(seconds=0.2),
            )
        except Exception as e:
            self.get_logger().warn(f'Waiting for TF {BASE_FRAME} <- {self.camera_frame}: {e}')
            return

        now_msg = self.get_clock().now().to_msg()
        debug_img = self.cv_image.copy()
        detected_by_type = self.detection(debug_img)

        for ore_type, candidates in detected_by_type.items():
            # On first detection, sort top-to-bottom then left-to-right for deterministic _1 / _2
            if not self.ore_memory[ore_type]:
                candidates.sort(key=lambda item: (item[2], item[1]))

            used_ids = set()
            for _, cX, cY, (bx, by, bw, bh) in candidates:
                ore_id = self.assign_stable_id(ore_type, cX, cY, used_ids)
                if ore_id is None:
                    continue

                pos_base = self.get_3d_in_base(cX, cY, cam_to_base, now_msg)
                if pos_base is not None:
                    if ore_id in self.ore_positions:
                        ox, oy, oz = self.ore_positions[ore_id]
                        nx, ny, nz = pos_base
                        self.ore_positions[ore_id] = (
                            EMA_ALPHA * nx + (1.0 - EMA_ALPHA) * ox,
                            EMA_ALPHA * ny + (1.0 - EMA_ALPHA) * oy,
                            EMA_ALPHA * nz + (1.0 - EMA_ALPHA) * oz,
                        )
                    else:
                        self.ore_positions[ore_id] = pos_base

                # Annotate debug image
                draw_col = ORE_DRAW_COLOURS.get(ore_type, (255, 255, 255))
                cv2.rectangle(debug_img, (bx, by), (bx + bw, by + bh), draw_col, 2)
                cv2.circle(debug_img, (cX, cY), 4, draw_col, -1)
                cv2.putText(
                    debug_img,
                    ore_id,
                    (bx, max(15, by - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    draw_col,
                    2,
                )

        # Continuously broadcast all settled ore transforms
        transforms = []
        for ore_id, (px, py, pz) in self.ore_positions.items():
            t = TransformStamped()
            t.header.stamp = now_msg
            t.header.frame_id = BASE_FRAME
            t.child_frame_id = ore_id
            t.transform.translation.x = px
            t.transform.translation.y = py
            t.transform.translation.z = pz
            t.transform.rotation.w = 1.0
            transforms.append(t)

        if transforms:
            self.tf_broadcaster.sendTransform(transforms)

        # Publish debug visualization image
        debug_msg = self.bridge.cv2_to_imgmsg(debug_img, encoding='bgr8')
        debug_msg.header.stamp = now_msg
        debug_msg.header.frame_id = self.camera_frame
        self.debug_pub.publish(debug_msg)


def main():
    rclpy.init()
    node = Task4a()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
