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
from geometry_msgs.msg import TransformStamped, PointStamped
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point
from rclpy.time import Time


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

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # HSV ranges tuned from saved frames of the simulation
    # azurite=blue, malachite=green, vanadinite=orange
    colour_ranges = {
        'azurite_ore':   (np.array([100, 150,  50]), np.array([130, 255, 255])),
        'malachite_ore': (np.array([ 35, 150,  80]), np.array([ 90, 255, 255])),
        'vanadinite_ore':(np.array([  0,  90,  80]), np.array([ 25, 255, 255])),
    }

    kernel   = np.ones((5, 5), np.uint8)
    MIN_AREA = 50
    MAX_AREA = 5000

    # BGR colours matching each ore type
    ore_colours = {
        'azurite_ore':   (255,  80,   0),   # blue
        'malachite_ore': (  0, 210,   0),   # green
        'vanadinite_ore':(  0, 50, 255),   # orange
    }

    for ore_type, (lower, upper) in colour_ranges.items():

        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Get image dimensions
        height, width = mask.shape
        
        # Black out the left 35% of the screen.
        # 35% safely covers the Mars ground on the far left, while ensuring
        # we don't accidentally chop the left edge of the top-left ore!
        mask[:, 0 : int(width * 0.35)] = 0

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

            # ignore the bottom strip where the white bin / floor lives
            if cY > 390:
                continue

            # draw detection using the ore's own colour
            draw_colour = ore_colours[ore_type]
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(image, (x, y), (x + w, y + h), draw_colour, 2)
            cv2.circle(image, (cX, cY), 5, draw_colour, -1)
            cv2.putText(image, ore_type, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, draw_colour, 1)

            center_ore_list.append((cX, cY))
            ore_type_list.append(ore_type)

    ############################################s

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

        # camera intrinsics (filled by caminfocb)
        self.fx = None
        self.fy = None
        self.cx_cam = None
        self.cy_cam = None
        self.camera_frame = None

        # spatial memory to keep ore IDs stable: {'azurite_ore': {'azurite_ore_1': (cX, cY), ...}, ...}
        self.ore_memory = {
            'azurite_ore': {},
            'malachite_ore': {},
            'vanadinite_ore': {}
        }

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

        # convert ROS Image to numpy array; 32FC1 gives float32 values in metres
        depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')

        # replace NaN / inf / zero with 0 so median sampling ignores them
        depth = np.where(np.isfinite(depth) & (depth > 0.0), depth, 0.0)

        self.depth_image = depth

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

        # k is the 3x3 pinhole camera matrix flattened row-by-row:
        #   k = [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        self.fx = data.k[0]
        self.fy = data.k[4]
        self.cx_cam = data.k[2]
        self.cy_cam = data.k[5]
        
        # dynamically read the camera frame name from the topic header!
        self.camera_frame = data.header.frame_id

        ############################################


    def process_image(self):
        '''
        Description:    Timer function used to detect the ores and publish a transform for
                        each one on its estimated position.

        Args:
        Returns:
        '''

        ############ ADD YOUR CODE HERE ############

        # skip until all three streams have arrived
        if self.cv_image is None or self.depth_image is None or self.fx is None or self.camera_frame is None:
            return

        display_image = self.cv_image.copy()

        center_ore_list, ore_type_list = detect_ores(display_image)

        # show what we are detecting
        cv2.imshow('Ore Detection', display_image)
        cv2.waitKey(1)
        
        # Save the annotated frame continuously for submission/evaluation
        cv2.imwrite('SC#3124_task1A_detection.png', display_image)

        # ---- Objective 2: depth sampling + TF broadcast ----

        # look up the camera-to-base_link transform once per frame
        try:
            cam_to_base = self.tf_buffer.lookup_transform(
                'base_link', self.camera_frame, Time(), rclpy.duration.Duration(seconds=0.5)
            )
        except Exception as e:
            self.get_logger().warn(f'TF lookup failed: {e}')
            return

        transforms_to_send = []
        
        # Keep track of which IDs have been claimed in this specific frame
        used_ids = set()

        for (cX, cY), ore_type in zip(center_ore_list, ore_type_list):

            # --- 3. Assign stable ID (_1 or _2) using Spatial Memory ---
            stable_id = None
            best_dist = 80.0  # max pixels an ore can move between frames

            # try to match with an existing ID from previous frames
            for existing_id, (old_cX, old_cY) in self.ore_memory[ore_type].items():
                if existing_id in used_ids:
                    continue  # this ID was already claimed by another ore in this frame
                    
                dist = math.hypot(cX - old_cX, cY - old_cY)
                if dist < best_dist:
                    stable_id = existing_id
                    best_dist = dist
            
            # if no match was close enough, assign an unused ID
            if stable_id is None:
                if f'{ore_type}_1' not in used_ids:
                    stable_id = f'{ore_type}_1'
                elif f'{ore_type}_2' not in used_ids:
                    stable_id = f'{ore_type}_2'
                else:
                    stable_id = f'{ore_type}_3'  # fallback
            
            # mark this ID as used for this frame
            used_ids.add(stable_id)
            # update memory with the latest position
            self.ore_memory[ore_type][stable_id] = (cX, cY)

            # --- 2a. sample depth from a 9x9 patch around the centre pixel ---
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

            # --- 2b. deproject pixel to 3D point in camera frame ---
            X_cam = (cX - self.cx_cam) * Z / self.fx
            Y_cam = (cY - self.cy_cam) * Z / self.fy
            Z_cam = Z

            # --- 2c. transform camera point into base_link ---
            pt_cam = PointStamped()
            pt_cam.header.frame_id = self.camera_frame
            pt_cam.header.stamp = self.get_clock().now().to_msg()
            pt_cam.point.x = X_cam
            pt_cam.point.y = Y_cam
            pt_cam.point.z = Z_cam

            pt_base = do_transform_point(pt_cam, cam_to_base)

            # --- 2d. build and queue the transform ---
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = 'base_link'
            t.child_frame_id = stable_id
            t.transform.translation.x = pt_base.point.x
            t.transform.translation.y = pt_base.point.y
            t.transform.translation.z = pt_base.point.z
            t.transform.rotation.w = 1.0              # no rotation

            transforms_to_send.append(t)

        # send all transforms in one call
        if transforms_to_send:
            self.br.sendTransform(transforms_to_send)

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
