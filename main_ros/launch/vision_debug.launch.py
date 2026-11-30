"""Every detector at once on the real camera, drawn on /vision/overlay (for Foxglove).

    ros2 launch main_ros vision_debug.launch.py                 # camera + all detectors
    ros2 launch main_ros vision_debug.launch.py camera:=false   # camera already running
    ros2 launch main_ros vision_debug.launch.py boxes:=false    # without the box models

Starts (all switched on, unlike a mission, which turns each one on only when it needs
it): the camera pipeline (vision.launch.py), aruco_detector, logo_detector, box_far,
box_target, qr_reader and vision_overlay. Foxglove: an Image panel on /vision/overlay.

Models: main_ros/main_ros/vision/models/, the TensorRT .engine when it is there (built
on the Jetson), else the .onnx. Every network runs at rate_hz (default 2): the Jetson
runs them one after another, so keep it low.
"""
# Author: Raymundo Gomez

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

MODELS = {'logo': 'logos_yolo11n', 'box_far': 'boxes_seg_v1', 'box_near': 'boxes_seg_v2'}


def _model(name):
    import main_ros
    folder = os.path.join(os.path.dirname(os.path.realpath(main_ros.__file__)),
                          'vision', 'models')
    for ext in ('.engine', '.onnx'):
        path = os.path.join(folder, name + ext)
        if os.path.isfile(path):
            return path
    return os.path.join(folder, name + '.onnx')        # the node says it is missing


def _detectors(context):
    image = LaunchConfiguration('image_topic').perform(context)
    rate = float(LaunchConfiguration('rate_hz').perform(context))
    boxes = LaunchConfiguration('boxes').perform(context).lower() == 'true'
    config = os.path.join(get_package_share_directory('main_ros'), 'config')
    nodes = [
        Node(package='main_ros', executable='aruco_detector', name='aruco_detector',
             parameters=[os.path.join(config, 'aruco_localization.yaml'),
                         {'image_topic': image}], output='screen'),
        Node(package='main_ros', executable='logo_detector', name='logo_detector',
             parameters=[{'model': _model(MODELS['logo']), 'image_topic': image,
                          'max_rate_hz': rate, 'enabled': True}], output='screen'),
        Node(package='main_ros', executable='qr_reader', name='qr_reader',
             parameters=[{'image_topic': image, 'enabled': True}], output='screen'),
        Node(package='main_ros', executable='vision_overlay', name='vision_overlay',
             parameters=[{'image_topic': image}], output='screen'),
    ]
    if boxes:
        nodes += [
            Node(package='main_ros', executable='box_target', name='box_far',
                 parameters=[{'model': _model(MODELS['box_far']),
                              'settings': os.path.join(config, 'box_far.yaml'),
                              'image_topic': image, 'max_rate_hz': rate,
                              'enabled': True}], output='screen'),
            Node(package='main_ros', executable='box_target', name='box_target',
                 parameters=[{'model': _model(MODELS['box_near']), 'image_topic': image,
                              'min_conf': 0.45, 'low_conf': 0.20,
                              'min_color_fraction': 0.15, 'max_rate_hz': rate,
                              'enabled': True}], output='screen'),
        ]
    return nodes


def generate_launch_description():
    vision = os.path.join(get_package_share_directory('main_ros'), 'launch',
                          'vision.launch.py')
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='true',
                              description='start the camera pipeline (vision.launch.py)'),
        DeclareLaunchArgument('image_topic', default_value='/camera/image_rect'),
        DeclareLaunchArgument('rate_hz', default_value='2.0',
                              description='frames per second each network processes'),
        DeclareLaunchArgument('boxes', default_value='true',
                              description='also the two box models'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(vision),
                                 condition=IfCondition(LaunchConfiguration('camera'))),
        OpaqueFunction(function=_detectors),
    ])
