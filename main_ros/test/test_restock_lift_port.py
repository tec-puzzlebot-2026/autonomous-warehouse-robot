"""restock_ports.lift_to (deliver_only): its lift publisher exists only while the lift
moves. pick_back aborts when anyone else can publish on forklift/target_height_mm
("otro publicador controla base o elevador"), so a publisher kept for the whole run
made every pick fail. No ROS needed: the node and the messages are stubbed."""
# Author: Raymundo Gomez

import importlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_pick_back_ir import ROS, _Stubs  # noqa: E402

MORE = ROS + ('visualization_msgs', 'warehouse_msgs', 'action_msgs', 'rclpy_action',
              'tf2_geometry_msgs', 'diagnostic_msgs', 'std_srvs')


class _MoreStubs(_Stubs):
    def find_spec(self, name, path, target=None):
        if name.split('.')[0] in MORE:
            import importlib.machinery
            return importlib.machinery.ModuleSpec(name, self, is_package=True)


def _ports_module():
    try:
        return importlib.import_module('main_ros.restock.restock_ports')
    except ImportError:
        stubs = _MoreStubs()
        sys.meta_path.insert(0, stubs)
        try:
            return importlib.import_module('main_ros.restock.restock_ports')
        finally:
            sys.meta_path.remove(stubs)


class FakeNode:
    def __init__(self):
        self.pubs, self.sent = [], []

    def create_publisher(self, _type, topic, _qos):
        node = self

        class Pub:
            def publish(self, msg):
                node.sent.append((topic, getattr(msg, 'data', msg)))
        pub = Pub()
        self.pubs.append(pub)
        return pub

    def destroy_publisher(self, pub):
        self.pubs.remove(pub)


def test_the_lift_publisher_lives_only_while_the_lift_moves():
    rp = _ports_module()
    p = object.__new__(rp.RestockPorts)
    p.node, p.topics = FakeNode(), dict(rp.DEFAULT_TOPICS)
    p.lift_pub, p.lift_height = None, 0.0
    handle = p.lift_to(31.0)
    assert len(p.node.pubs) == 1                       # publishing while it moves
    assert not handle.done()                           # and sends the goal again
    assert len([s for s in p.node.sent if s[0] == p.topics['lift_goal']]) >= 2
    p.lift_height = 30.0
    assert handle.done()
    assert p.node.pubs == [] and p.lift_pub is None    # gone: pick_back can run
