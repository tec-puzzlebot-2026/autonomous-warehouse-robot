#!/usr/bin/env python3
"""
vision_host.py - every neural detector in ONE process (installed as `vision_gpu`).

On the Jetson Nano 2 GB each process that touches the GPU pays for its own CUDA
context and its own copy of the TensorRT runtime state. Three detector processes
(logo_detector, box_far, box_target) pay that three times out of a 2 GB memory that the
CPU and the GPU share. Here they are three ordinary nodes in one process: one CUDA
context, one executor, so the inferences also take turns on the GPU instead of
fighting over it. Topics, node names and ~/enable switches are exactly those of the
separate executables, so nothing else in the system notices the difference.

    ros2 run main_ros vision_gpu \\
        logo_detector.model=/path/logos_yolo11n.engine logo_detector.max_rate_hz=2.0 \\
        box_far.model=/path/boxes_seg_v1.engine box_far.enabled=false \\
        box_target.model=/path/boxes_seg_v2.engine box_target.min_conf=0.45 \\
        all.image_topic=/camera/image_rect all.use_sim_time=false

Arguments are  <node>.<parameter>=<value>  (the value is read as YAML, like ros2's -p:
write 5.0, not 5, for a float parameter) and  all.<parameter>=<value>  for every node.
(No ':=': ROS would take such words for old-style name remaps.)
A node named logo* runs the logo detector, any other name the box detector
(box_target_node.py); <node>.kind=logo|box overrides that.

If any model fails to load the whole process exits with an error, so the Program
Manager reports it at bring-up instead of a detector silently missing for the mission.
"""
# Author: Raymundo Gomez

import sys

import yaml


def parse_args(argv):
    """['box_far.model=a.engine', 'all.use_sim_time=false'] ->
    {'box_far': {'model': 'a.engine', 'use_sim_time': False}} (node order kept)."""
    nodes, common = {}, {}
    for tok in argv:
        if ':=' in tok:
            raise ValueError(f'"{tok}": write <node>.<parameter>=<value> (no ":=")')
        left, sep, value = tok.partition('=')
        node, dot, key = left.partition('.')
        if not sep or not dot or not node or not key:
            raise ValueError(f'"{tok}" is not <node>.<parameter>=<value>')
        val = yaml.safe_load(value) if value.strip() else ''
        if val is None:
            val = ''
        (common if node == 'all' else nodes.setdefault(node, {}))[key] = val
    if not nodes:
        raise ValueError('no detector given (e.g. box_far.model=/path/model.engine)')
    for params in nodes.values():
        for key, val in common.items():
            params.setdefault(key, val)
    return nodes


def node_kind(name, params):
    kind = str(params.pop('kind', '') or ('logo' if name.startswith('logo') else 'box'))
    if kind not in ('logo', 'box'):
        raise ValueError(f'{name}: kind must be logo or box, got "{kind}"')
    return kind


def main(args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.utilities import remove_ros_args

    from main_ros.vision.boxes.box_target_node import BoxTargetNode
    from main_ros.vision.logos.logo_detector_node import LogoDetectorNode

    argv = remove_ros_args(args=sys.argv if args is None else args)[1:]
    try:
        specs = parse_args(argv)
        kinds = {name: node_kind(name, p) for name, p in specs.items()}
    except ValueError as e:
        print(f'vision_gpu: {e}\n\n{__doc__}', file=sys.stderr)
        sys.exit(2)

    rclpy.init(args=args)
    executor = SingleThreadedExecutor()
    nodes = []
    exit_code = 0
    try:
        for name, params in specs.items():
            cls = LogoDetectorNode if kinds[name] == 'logo' else BoxTargetNode
            overrides = [Parameter(k, value=v) for k, v in params.items()]
            try:
                node = cls(name, parameter_overrides=overrides)
            except (KeyboardInterrupt, ExternalShutdownException):
                raise
            except BaseException as e:            # the node already logged why
                print(f'vision_gpu: {name} failed to start ({type(e).__name__}: {e}); '
                      'exiting so the Program Manager sees it', file=sys.stderr)
                exit_code = 1
                break
            nodes.append(node)
            executor.add_node(node)
        if exit_code == 0:
            nodes[0].get_logger().info(
                'vision_gpu: %s in one process' % ', '.join(n.get_name() for n in nodes))
            executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for node in nodes:
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
