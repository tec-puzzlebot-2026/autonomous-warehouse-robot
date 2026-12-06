"""Start the seven supporting terminals for the physical classical-face pickup.

Terminal 8 stays interactive: ros2 run main_ros forklift_trial_dashboard ...
The neural detector is optional because the classical trial uses camera/image_rect.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import main_ros

# The engines sit in the source tree (git-ignored, built on the Jetson), reached
# through the symlink install like program_manager's default_models_dir().
MODELS = os.path.join(os.path.dirname(os.path.realpath(main_ros.__file__)), 'vision', 'models')


def generate_launch_description():
    share = get_package_share_directory('main_ros')
    fpga = LaunchConfiguration('fpga_port')
    calibration = LaunchConfiguration('calibration')
    control_socket = LaunchConfiguration('control_socket')
    use_lidar = LaunchConfiguration('start_lidar')
    use_detector = LaunchConfiguration('start_detector')
    use_support_case = LaunchConfiguration('start_support_case')
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'vision.launch.py')),
        launch_arguments={'framerate': LaunchConfiguration('camera_framerate')}.items())
    description = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'robot_description.launch.py')),
        launch_arguments={'urdf': os.path.join(share, 'config', 'puzzlebot_real.urdf'),
                          'use_sim_time': 'false'}.items())
    return LaunchDescription([
        DeclareLaunchArgument(
            'fpga_port', default_value='/dev/serial/by-id/usb-SIPEED_JTAG_Debugger_FactoryAIOT_Pro-if01-port0'),
        DeclareLaunchArgument('calibration', default_value=os.path.expanduser('~/forklift_ws/calibracion_elevador.json')),
        DeclareLaunchArgument('control_socket', default_value='/tmp/control_forklift-trial.sock'),
        DeclareLaunchArgument('pick_config', default_value='pick_real_10cm_classical_trial.json'),
        DeclareLaunchArgument('camera_framerate', default_value='15'),
        DeclareLaunchArgument('start_lidar', default_value='false'),
        DeclareLaunchArgument('start_support_case', default_value='true'),
        DeclareLaunchArgument('start_detector', default_value='false'),
        DeclareLaunchArgument('box_model', default_value=os.path.join(MODELS, 'boxes_seg_v2.engine')),
        # Terminal 1: micro-ROS and the /cmd_vel_in velocity relay.
        ExecuteProcess(cmd=['ros2', 'run', 'main_ros', 'jetson_bringup_script', '--no-camera'],
                       output='screen', condition=IfCondition(use_lidar)),
        ExecuteProcess(cmd=['ros2', 'run', 'main_ros', 'jetson_bringup_script',
                            '--no-camera', '--no-lidar'],
                       output='screen', condition=UnlessCondition(use_lidar)),
        # Terminal 2: no motion_model:=calibrated until the calibration file exists.
        Node(package='main_ros', executable='wheel_odometry', name='wheel_odometry',
             output='screen', parameters=[{'use_sim_time': False, 'input': 'encoders',
                                           'publish_rate_hz': 20.0}]),
        # Terminal 3: camera and robot description.
        camera,
        description,
        Node(package='main_ros', executable='forklift_support_case',
             name='forklift_camera_case', output='screen',
             condition=IfCondition(use_support_case)),
        # Terminal 4: optional neural detector; classical pickup does not need it.
        Node(package='main_ros', executable='box_target', name='box_target',
             output='screen', condition=IfCondition(use_detector),
             parameters=[{'use_sim_time': False, 'enabled': False,
                          'model': LaunchConfiguration('box_model'),
                          'settings': os.path.join(share, 'config', 'near_box.yaml'),
                          'image_topic': '/camera/image_rect',
                          'max_rate_hz': 2.0}]),
        # Terminal 5: unique owner of the FPGA's UART.
        ExecuteProcess(cmd=['ros2', 'run', 'main_ros', 'forklift_controller',
                            '--port', fpga, '--calibration', calibration,
                            '--socket', control_socket], output='screen'),
        # Terminal 6: waits for real FPGA telemetry and calibration, then runs operate.
        ExecuteProcess(cmd=['ros2', 'run', 'main_ros', 'forklift_operate_when_ready',
                            '--port', fpga, '--calibration', calibration,
                            '--socket', control_socket, '--timeout', '60'], output='screen'),
        # Terminal 7: action server and its velocity relay.
        Node(package='main_ros', executable='forklift_bridge', name='forklift_bridge',
             output='screen', parameters=[{'use_sim_time': False,
                                           'pick_config': LaunchConfiguration('pick_config'),
                                           'base_cmd_topic': '/cmd_vel_in'}]),
    ])
