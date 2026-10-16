#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1A of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ Team-ID ]
# Author List:		[ Names of team members worked on this file separated by Comma: Name1, Name2, ... ]
# Filename:		    task1a_boilerplate.py
# Functions:
#			        [ Comma separated list of functions in this file ]
# Nodes:		    Add your publishing and subscribing node
#                   Example:
#			        Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw, /etc... ]


################### IMPORT MODULES #######################

import rclpy
import sys
import cv2
import math
import tf2_ros
import numpy as np
from rclpy.node import Node
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image
from geometry_msgs.msg import PointStamped
from tf2_geometry_msgs import do_transform_point


##################### TASK CONSTANTS #######################

# Two ores of each type are spawned - six in all - told apart by an id of 1 or 2.
ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

# The RealSense topics. The depth image is ALIGNED to the colour image.
color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

# The parent frame every ore transform is published against.
base_frame = 'base_link'


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Description:    Function to detect the ores present in a colour image frame and
                    return the pixel location and the type of each one found.

    Args:
        image                   (Image):    Input colour image frame received from the camera topic

    Returns:
        center_ore_list         (list):     Center pixel (cX, cY) of every ore detected in the frame
        ore_type_list           (list):     Type of each ore detected, taken from 'ore_types'
    '''

    ############ Function VARIABLES ############

    # ->  You can remove these variables if needed. These are just for suggestions to let you get started

    center_ore_list = []
    ore_type_list = []

    ############ ADD YOUR CODE HERE ############

    # convert to hsv for color thresholding
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # hsv ranges tuned from saved frames
    # azurite = blue, malachite = green, vanadinite = orange
    # kept saturation high to avoid detecting the ground
    colour_ranges = {
        'azurite_ore':   (np.array([100, 150,  50]), np.array([130, 255, 255])),
        'malachite_ore': (np.array([ 35, 150,  80]), np.array([ 90, 255, 255])),
        'vanadinite_ore':(np.array([  5, 180, 150]), np.array([ 25, 255, 255])),
    }

    kernel = np.ones((5, 5), np.uint8)
    MIN_AREA = 100
    MAX_AREA = 5000   # anything bigger is probably the ground

    for ore_type, (lower, upper) in colour_ranges.items():

        mask = cv2.inRange(hsv, lower, upper)

        # clean up the mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < MIN_AREA or area > MAX_AREA:
                continue

            M = cv2.moments(contour)
            if M['m00'] == 0:
                continue
            cX = int(M['m10'] / M['m00'])
            cY = int(M['m01'] / M['m00'])

            # filter out the floor / white bin which is lower in the image
            if cY > 380:
                continue

            # draw bounding box and center dot
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(image, (cX, cY), 5, (0, 0, 255), -1)

            center_ore_list.append((cX, cY))
            ore_type_list.append(ore_type)

    ############################################

    return center_ore_list, ore_type_list


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to detect the ores in the cell and
                    broadcast a transform for each one.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ore_tf
        '''

        super().__init__('ore_tf_publisher')                                            # registering node

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        image_processing_rate = 0.2                                                     # rate of time to process image (seconds)
        self.bridge = CvBridge()                                                        # initialise CvBridge object for image conversion
        self.tf_buffer = tf2_ros.buffer.Buffer()                                        # buffer time used for listening transforms
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)                                    # object as transform broadcaster to send transform wrt some frame_id
        self.timer = self.create_timer(image_processing_rate, self.process_image)       # creating a timer based function which gets called on every 0.2 seconds (as defined by 'image_processing_rate' variable)

        self.cv_image = None                                                            # colour raw image variable (from colorimagecb())
        self.depth_image = None                                                         # depth image variable (from depthimagecb())
        self.cam_info = None                                                            # camera intrinsics variable (from caminfocb())

        ############ ADD YOUR CODE HERE ############

        # to keep track of which detection is ore _1 vs _2 across frames
        self.ore_id_map = {}

        ############################################


    def depthimagecb(self, data):
        '''
        Description:    Callback function for the aligned depth camera topic.
                        Use this function to receive the depth image and convert it to a CV2 image.

        Args:
            data (Image):    Input depth image frame received from the aligned depth camera topic

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # passthrough keeps the float32 metres format
        self.depth_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')

        ############################################


    def colorimagecb(self, data):
        '''
        Description:    Callback function for the colour camera raw topic.
                        Use this function to receive the raw image and convert it to a CV2 image.

        Args:
            data (Image):    Input coloured raw image frame received from the image_raw camera topic

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')

        ############################################


    def caminfocb(self, data):
        '''
        Description:    Callback function for the camera info topic.
                        Use this function to receive the camera's intrinsic parameters.

        Args:
            data (CameraInfo):    Camera calibration published by the camera

        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # k matrix is row major: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        self.fx = data.k[0]
        self.fy = data.k[4]
        self.cx = data.k[2]
        self.cy = data.k[5]
        self.cam_info = data

        ############################################


    def process_image(self):
        '''
        Description:    Timer function used to detect the ores and publish a transform for
                        each one on its estimated position.

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # wait till we have all 3 inputs
        if self.cv_image is None or self.depth_image is None or self.cam_info is None:
            return

        # work on a copy so drawing doesnt mess up the original
        display_image = self.cv_image.copy()

        center_ore_list, ore_type_list = detect_ores(display_image)

        for (cX, cY), ore_type in zip(center_ore_list, ore_type_list):

            # get depth at the center pixel using a small patch + median
            patch = self.depth_image[max(0, cY - 4):cY + 5, max(0, cX - 4):cX + 5]
            valid = patch[np.isfinite(patch) & (patch > 0.0)]

            if valid.size == 0:
                continue
            z = float(np.median(valid))

            if not math.isfinite(z):
                continue

            # deproject pixel to 3d point in camera optical frame
            x_cam = (cX - self.cx) * z / self.fx
            y_cam = (cY - self.cy) * z / self.fy
            z_cam = z

            # transform the point from camera frame to base_link
            pt = PointStamped()
            pt.header.stamp    = self.get_clock().now().to_msg()
            pt.header.frame_id = self.cam_info.header.frame_id
            pt.point.x = x_cam
            pt.point.y = y_cam
            pt.point.z = z_cam

            try:
                tf = self.tf_buffer.lookup_transform(
                    base_frame,
                    self.cam_info.header.frame_id,
                    rclpy.time.Time()
                )
                pt_base = do_transform_point(pt, tf)
            except Exception:
                continue

            # filter out false positives on the floor (like the white bin)
            if pt_base.point.z < 0.1 or pt_base.point.z > 0.6:
                continue

            # assign id (_1 or _2) and keep it consistent across frames
            if ore_type not in self.ore_id_map:
                self.ore_id_map[ore_type] = [(cX, cY)]
                ore_id = 1
            else:
                stored = self.ore_id_map[ore_type]
                distances = [math.hypot(cX - sx, cY - sy) for sx, sy in stored]
                nearest_idx = int(np.argmin(distances))
                min_dist = distances[nearest_idx]

                if min_dist < 100:
                    # close enough, its the same ore
                    self.ore_id_map[ore_type][nearest_idx] = (cX, cY)
                    ore_id = nearest_idx + 1
                elif len(stored) < 2:
                    # far away and we havent seen a second one yet
                    self.ore_id_map[ore_type].append((cX, cY))
                    ore_id = 2
                else:
                    self.ore_id_map[ore_type][nearest_idx] = (cX, cY)
                    ore_id = nearest_idx + 1

            child_frame = f'{ore_type}_{ore_id}'

            # put the label on the image
            cv2.putText(
                display_image, child_frame,
                (cX - 60, cY - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
            )

            # publish transform
            t = TransformStamped()
            t.header.stamp    = self.get_clock().now().to_msg()
            t.header.frame_id = base_frame
            t.child_frame_id  = child_frame

            t.transform.translation.x = float(pt_base.point.x)
            t.transform.translation.y = float(pt_base.point.y)
            t.transform.translation.z = float(pt_base.point.z)

            t.transform.rotation.x = 0.0
            t.transform.rotation.y = 0.0
            t.transform.rotation.z = 0.0
            t.transform.rotation.w = 1.0

            self.br.sendTransform(t)

        cv2.imshow('Ore Detection', display_image)
        cv2.waitKey(1)

        ############################################


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the ore_tf
                    class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('ore_tf_process')                      # creating ROS node

    node.get_logger().info('Node created: Ore tf process')          # logging information

    ore_tf_class = ore_tf()                                         # creating a new object for class 'ore_tf'

    rclpy.spin(ore_tf_class)                                        # spining on the object to make it alive in ROS 2 DDS

    ore_tf_class.destroy_node()                                     # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()
