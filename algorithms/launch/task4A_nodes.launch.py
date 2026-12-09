#!/usr/bin/env python3
"""
Launch file for Task 4A perception node.
Defaults to real hardware (use_sim_time:=false).
For local Gazebo testing, pass: use_sim_time:=true
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='Use simulation clock (true for Gazebo, false for real hardware)',
        ),
        Node(
            package='algorithms',
            executable='task4a_perception.py',
            name='task4a_perception',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
    ])
