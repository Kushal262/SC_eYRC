#!/usr/bin/env python3
"""
HSV Tuner - drag the sliders until ONLY the ore you want is white in the mask window.
Run this with the simulation running:
    ros2 run algorithms hsv_tuner.py
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np


class HsvTuner(Node):

    def __init__(self):
        super().__init__('hsv_tuner')
        self.bridge = CvBridge()
        self.cv_image = None

        self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.image_cb,
            10
        )

        cv2.namedWindow('Original', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Mask',     cv2.WINDOW_NORMAL)

        # start with values close to vanadinite (orange)
        cv2.createTrackbar('H min', 'Mask',   5, 179, lambda x: None)
        cv2.createTrackbar('H max', 'Mask',  25, 179, lambda x: None)
        cv2.createTrackbar('S min', 'Mask', 150, 255, lambda x: None)
        cv2.createTrackbar('S max', 'Mask', 255, 255, lambda x: None)
        cv2.createTrackbar('V min', 'Mask', 150, 255, lambda x: None)
        cv2.createTrackbar('V max', 'Mask', 255, 255, lambda x: None)

        self.timer = self.create_timer(0.05, self.update)

    def image_cb(self, msg):
        self.cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

    def update(self):
        if self.cv_image is None:
            return

        h_min = cv2.getTrackbarPos('H min', 'Mask')
        h_max = cv2.getTrackbarPos('H max', 'Mask')
        s_min = cv2.getTrackbarPos('S min', 'Mask')
        s_max = cv2.getTrackbarPos('S max', 'Mask')
        v_min = cv2.getTrackbarPos('V min', 'Mask')
        v_max = cv2.getTrackbarPos('V max', 'Mask')

        hsv   = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2HSV)
        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, s_max, v_max])
        mask  = cv2.inRange(hsv, lower, upper)

        # print current values to terminal so you can copy them
        print(f'\rlower=[{h_min:3d}, {s_min:3d}, {v_min:3d}]  upper=[{h_max:3d}, {s_max:3d}, {v_max:3d}]', end='', flush=True)

        cv2.imshow('Original', self.cv_image)
        cv2.imshow('Mask',     mask)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = HsvTuner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
