#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  Launch file for Task 3B starting all four nodes:
*    - task3B_perception.py
*    - task3B_manipulation.py
*    - task3B_planning.py
*    - task3B_navigation.py
*
*  Usage:
*    ros2 launch algorithms task3B_nodes.launch.py
*
*****************************************************************************************
'''

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    perception_node = Node(
        package='algorithms',
        executable='task3B_perception.py',
        name='task3b_perception',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    manipulation_node = Node(
        package='algorithms',
        executable='task3B_manipulation.py',
        name='task3b_manipulation',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    planning_node = Node(
        package='algorithms',
        executable='task3B_planning.py',
        name='task3b_planning',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    navigation_node = Node(
        package='algorithms',
        executable='task3B_navigation.py',
        name='task3b_navigation',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    return LaunchDescription([
        perception_node,
        manipulation_node,
        planning_node,
        navigation_node,
    ])

