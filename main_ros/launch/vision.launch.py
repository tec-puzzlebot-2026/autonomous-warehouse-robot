"""Runtime vision pipeline: camera -> colour correction -> rectification.

    ros2 launch main_ros vision.launch.py                         # C++ camera (default)
    ros2 launch main_ros vision.launch.py framerate:=10
    ros2 launch main_ros vision.launch.py camera_impl:=python     # Python nodes (calibration)
    ros2 launch main_ros vision.launch.py camera_impl:=python rectifier:=image_proc
    ros2 launch main_ros vision.launch.py apply_color:=false

camera_impl:=cpp  one C++ node (main_ros_cpp csi_camera): capture, colour correction and
                  rectification in one pass; /camera/image_rect, /camera/camera_info,
                  /camera/image_raw and /camera/image_rect/compressed (JPEG, for Foxglove
                  over Wi-Fi), each computed only while someone subscribes. Its tables are
                  made here, at launch, from the same calibration files (rect_tables.py).
camera_impl:=python  camera_node.py + image_processing_node.py (+ /camera/image_cc, and the
                  set_camera_info service the calibration tools need).
"""
import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue

# Edit the default folder in main_ros/vision/calibration/calib_io.py
from main_ros.vision.camera.calibration.calib_io import DEFAULT_CAMERA_CALIB_DIR  # noqa: E402


def generate_launch_description():
    calib_dir = LaunchConfiguration('calib_dir')
    rectifier = LaunchConfiguration('rectifier')
    apply_color = LaunchConfiguration('apply_color')

    impl = LaunchConfiguration('camera_impl')
    is_python = PythonExpression(["'", impl, "' == 'python'"])
    use_opencv = PythonExpression(["'", rectifier, "' == 'opencv'"])
    use_image_proc = PythonExpression(["'", impl, "' == 'python' and '", rectifier,
                                       "' == 'image_proc'"])
    color_on = PythonExpression(["'", apply_color, "'.lower() == 'true'"])
    run_processing = PythonExpression(
        ["'", impl, "' == 'python' and ('", rectifier, "' == 'opencv' or '", apply_color,
         "'.lower() == 'true')"])
    rectify_input = PythonExpression(
        ["'/camera/image_cc' if '", apply_color, "'.lower() == 'true' else '/camera/image_raw'"])

    args = [
        DeclareLaunchArgument('camera_impl', default_value='cpp',
                              description='cpp (main_ros_cpp csi_camera) | python'),
        DeclareLaunchArgument('framerate', default_value='15',
                              description='camera frames per second (the detectors use 2-5)'),
        DeclareLaunchArgument('threads', default_value='2',
                              description='cpp: threads for colour + rectification'),
        DeclareLaunchArgument('jpeg_quality', default_value='60',
                              description='cpp: /camera/image_rect/compressed quality (1-100)'),
        DeclareLaunchArgument('compressed_rate_hz', default_value='15.0',
                              description='cpp: max rate of /camera/image_rect/compressed'),
        DeclareLaunchArgument('calib_dir', default_value=DEFAULT_CAMERA_CALIB_DIR),
        DeclareLaunchArgument('rectifier', default_value='opencv',
                              description='opencv (main_ros node) | image_proc (image_pipeline)'),
        DeclareLaunchArgument('apply_color', default_value='true'),
        DeclareLaunchArgument('alpha', default_value='-1.0',
                              description='OpenCV route: <0 use P from camera_info.yaml, '
                                          '0 crop, 1 keep all pixels'),
        DeclareLaunchArgument('width', default_value='640'),
        DeclareLaunchArgument('height', default_value='480'),
        DeclareLaunchArgument('flip_method', default_value='0'),
    ]

    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('main_ros'), 'launch', 'camera.launch.py')),
        launch_arguments={'calib_dir': calib_dir,
                          'width': LaunchConfiguration('width'),
                          'height': LaunchConfiguration('height'),
                          'framerate': LaunchConfiguration('framerate'),
                          'flip_method': LaunchConfiguration('flip_method')}.items(),
        condition=IfCondition(is_python),
    )
    cpp_camera = OpaqueFunction(function=_cpp_camera)

    processing = Node(
        package='main_ros', executable='image_processing', name='image_processing',
        output='screen', condition=IfCondition(run_processing),
        parameters=[{
            'calib_dir': ParameterValue(calib_dir, value_type=str),
            'apply_color': ParameterValue(color_on, value_type=bool),
            'apply_rectify': ParameterValue(use_opencv, value_type=bool),
            'alpha': ParameterValue(LaunchConfiguration('alpha'), value_type=float),
        }],
    )

    # image_pipeline route: image_proc::RectifyNode reads `image` and the sibling
    # camera_info (/camera/camera_info, published by camera_node with the same stamp).
    image_proc = ComposableNodeContainer(
        name='image_proc_container', namespace='camera',
        package='rclcpp_components', executable='component_container', output='screen',
        condition=IfCondition(use_image_proc),
        composable_node_descriptions=[
            ComposableNode(
                package='image_proc', plugin='image_proc::RectifyNode',
                name='rectify_node', namespace='camera',
                remappings=[('image', rectify_input), ('image_rect', '/camera/image_rect')],
                parameters=[{'interpolation': 1}],
            ),
        ],
    )
    return LaunchDescription(args + [camera, cpp_camera, processing, image_proc])


def _cpp_camera(context):
    """C++ camera: write its colour + rectification tables now, then start it."""
    def get(name):
        return LaunchConfiguration(name).perform(context)

    if get('camera_impl') != 'cpp':
        return []
    from main_ros.vision.camera import rect_tables
    width, height = int(get('width')), int(get('height'))
    mx, my, gains, info, notes = rect_tables.build(
        width, height, get('calib_dir'), alpha=float(get('alpha')),
        apply_color=get('apply_color').lower() == 'true')
    path = os.path.join(tempfile.gettempdir(),
                        f'main_ros_rect_tables_{os.getuid()}_{width}x{height}.bin')
    rect_tables.write(path, mx, my, gains, info)
    for n in notes:
        print(f'[vision.launch] {n}')
    return [Node(
        package='main_ros_cpp', executable='csi_camera', name='camera_node',
        namespace='camera', output='screen',
        parameters=[{
            'tables_file': path,
            'width': width, 'height': height,
            'framerate': int(get('framerate')),
            'flip_method': int(get('flip_method')),
            'threads': int(get('threads')),
            'jpeg_quality': int(get('jpeg_quality')),
            'compressed_rate_hz': float(get('compressed_rate_hz')),
        }],
    )]
