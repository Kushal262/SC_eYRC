#!/usr/bin/env python3

'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  Launch file for Task 3A starting all four nodes:
*    - task3A_perception.py
*    - task3A_manipulation.py
*    - task3A_planning.py
*    - task3A_navigation.py
*
*  Usage:
*    ros2 launch algorithms task3A_nodes.launch.py
*
*****************************************************************************************
'''

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    perception_node = Node(
        package='algorithms',
        executable='task3A_perception.py',
        name='task3a_perception',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    manipulation_node = Node(
        package='algorithms',
        executable='task3A_manipulation.py',
        name='task3a_manipulation',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    planning_node = Node(
        package='algorithms',
        executable='task3A_planning.py',
        name='task3a_planning',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    navigation_node = Node(
        package='algorithms',
        executable='task3A_navigation.py',
        name='task3a_navigation',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    return LaunchDescription([
        perception_node,
        manipulation_node,
        planning_node,
        navigation_node,
    ])
