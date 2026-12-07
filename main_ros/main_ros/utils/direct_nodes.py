"""direct_nodes.py — the camera and the robot description without a `ros2 launch` process
=========================================================================================
`ros2 launch` stays alive as a Python process next to the nodes it starts (with numpy
and OpenCV loaded for the camera's tables: tens of MB on the 2 GB Jetson Nano). These
two do the launch file's preparation, then REPLACE themselves (os.execv) with the node,
so only the node runs. Same nodes, names, topics and parameters as

    vision.launch.py (camera_impl:=cpp)     ->  ros2 run main_ros camera_direct
    robot_description.launch.py             ->  ros2 run main_ros robot_description_direct

The launch files stay for running by hand (and for camera_impl:=python).
"""
# Author: Raymundo Gomez
import argparse
import os
import tempfile

import yaml

from main_ros.control.direct_exec import find_executable


def _exec(package, executable, ros_args):
    path = find_executable(package, executable)
    argv = ([path] if path else ['ros2', 'run', package, executable]) + ['--ros-args'] + ros_args
    print(f'[{executable}] ' + ' '.join(argv), flush=True)
    os.execvp(argv[0], argv)


def _bool(text):
    return str(text).strip().lower() in ('true', '1', 'yes', 'on')


def camera_argv(a, tables_path):
    """ROS arguments of main_ros_cpp csi_camera, as vision.launch.py gives them."""
    return ['-r', '__node:=camera_node', '-r', '__ns:=/camera',
            '-p', f'tables_file:={tables_path}',
            '-p', f'width:={int(a.width)}', '-p', f'height:={int(a.height)}',
            '-p', f'framerate:={int(a.framerate)}', '-p', f'flip_method:={int(a.flip_method)}',
            '-p', f'threads:={int(a.threads)}', '-p', f'jpeg_quality:={int(a.jpeg_quality)}',
            '-p', f'compressed_rate_hz:={float(a.compressed_rate_hz)}']


def camera_main(argv=None):
    """C++ camera: write its colour + rectification tables, then become csi_camera."""
    from main_ros.vision.camera import rect_tables
    from main_ros.vision.camera.calibration.calib_io import DEFAULT_CAMERA_CALIB_DIR
    ap = argparse.ArgumentParser(description=camera_main.__doc__)
    ap.add_argument('--framerate', type=int, default=15)
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--calib-dir', default=DEFAULT_CAMERA_CALIB_DIR)
    ap.add_argument('--alpha', type=float, default=-1.0)
    ap.add_argument('--apply-color', default='true')
    ap.add_argument('--flip-method', type=int, default=0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--jpeg-quality', type=int, default=60)
    ap.add_argument('--compressed-rate-hz', type=float, default=15.0)
    a, _ = ap.parse_known_args(argv)
    mx, my, gains, info, notes = rect_tables.build(
        a.width, a.height, a.calib_dir, alpha=a.alpha, apply_color=_bool(a.apply_color))
    path = os.path.join(tempfile.gettempdir(),
                        f'main_ros_rect_tables_{os.getuid()}_{a.width}x{a.height}.bin')
    rect_tables.write(path, mx, my, gains, info)
    for n in notes:
        print(f'[camera_direct] {n}', flush=True)
    _exec('main_ros_cpp', 'csi_camera', camera_argv(a, path))


def description_params(urdf_text, use_sim_time):
    """robot_state_publisher's parameters file (the URDF is too long for -p)."""
    return {'/**': {'ros__parameters': {'robot_description': urdf_text,
                                        'use_sim_time': bool(use_sim_time)}}}


def description_main(argv=None):
    """robot_state_publisher with the URDF (as robot_description.launch.py)."""
    ap = argparse.ArgumentParser(description=description_main.__doc__)
    ap.add_argument('--urdf', required=True)
    ap.add_argument('--use-sim-time', default='false')
    a, _ = ap.parse_known_args(argv)
    with open(os.path.expanduser(a.urdf)) as f:
        urdf = f.read()
    path = os.path.join(tempfile.gettempdir(), f'main_ros_robot_description_{os.getuid()}.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(description_params(urdf, _bool(a.use_sim_time)), f,
                       default_flow_style=False, width=1 << 20)
    _exec('robot_state_publisher', 'robot_state_publisher',
          ['-r', '__node:=robot_state_publisher', '--params-file', path])
