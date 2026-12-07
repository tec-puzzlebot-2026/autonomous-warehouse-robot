"""forklift_bridge: a mission pick on the three-case config uses the camera's support case."""
import importlib
import os
import sys
import threading
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def _import_bridge():
    """The bridge module; without ROS, imported over stand-ins that are removed again
    right after (other tests must not see a fake rclpy)."""
    name = 'main_ros.manipulation.forklift_bridge'
    if name in sys.modules:
        return sys.modules[name]
    try:
        import rclpy  # noqa: F401
        import warehouse_msgs  # noqa: F401
        return importlib.import_module(name)
    except ImportError:
        pass
    added = []

    def mod(mname, **attrs):
        m = types.ModuleType(mname)
        m.__dict__.update(attrs)
        if mname not in sys.modules:
            sys.modules[mname] = m
            added.append(mname)
        return m

    class _Any:
        def __init__(self, *a, **k):
            pass

    class _Action:
        class Goal:
            LEVEL_FLOOR, LEVEL_1, LEVEL_2, LEVEL_MEASURED = 0, 1, 2, 3

        class Result:
            success, reason = False, ''

        class Feedback:
            phase = ''

    mod('rclpy', init=lambda **k: None)
    mod('rclpy.action', ActionServer=_Any, CancelResponse=_Any, GoalResponse=_Any)
    mod('rclpy.callback_groups', ReentrantCallbackGroup=_Any)
    mod('rclpy.executors', ExternalShutdownException=Exception, MultiThreadedExecutor=_Any)
    mod('rclpy.node', Node=object)
    mod('geometry_msgs')
    mod('geometry_msgs.msg', Twist=_Any)
    mod('std_msgs')
    class _Bool:
        def __init__(self, data=False):
            self.data = data

    mod('std_msgs.msg', Bool=_Bool, Float64=_Any, String=_Any)
    mod('warehouse_msgs')
    mod('warehouse_msgs.action', PickBox=_Action, SetDownBox=_Action)
    try:
        return importlib.import_module(name)
    finally:
        for mname in added:
            sys.modules.pop(mname, None)


class _Goal:
    def __init__(self, level, box_id='box_01'):
        self.request = types.SimpleNamespace(box_id=box_id, level=level, distance=0.12,
                                             support_height_mm=0.0)
        self.state = None

    is_cancel_requested = False

    def succeed(self):
        self.state = 'succeeded'

    def canceled(self):
        self.state = 'canceled'

    def publish_feedback(self, _fb):
        pass


def _bridge(case=None, case_wait=0.3):
    fb = _import_bridge()
    b = object.__new__(fb.ForkliftBridge)
    b.case_heights = {'PISO': 0.0, 'RACK': 28.5, 'PLATAFORMA': 60.0}
    b.case = ('', 0.0)
    b.case_wait = case_wait
    b.enables = []

    def enable(msg):            # forklift_support_case --on-demand answers when enabled
        b.enables.append(msg.data)
        if msg.data and case:
            b.case = (case, time.monotonic())
    b.case_enable_pub = types.SimpleNamespace(publish=enable)
    b.pick_cfg = {'face_source': 'classical', 'lift_max_height_mm': 246,
                  'camera_case_heights_mm': b.case_heights, 'first_level_mm': 20,
                  'min_pick_distance_m': 0.225, 'max_pick_distance_m': 0.368}
    b.lock = threading.Lock()
    b.calls = []
    def run_pick(gh, box, level, fwd=None, sup=None):
        # pick_back reads /forklift/support_case too: the classifier must still be on
        b.calls.append((level, fwd, sup, b.enables[-1] if b.enables else None))
        return True, '', False
    b.run_pick = run_pick
    b.get_logger = lambda: types.SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
    return b


def test_mission_floor_goal_on_a_rack_case_lifts_to_the_rack_height():
    b = _bridge('RACK')
    res = b.execute_pick(_Goal(level=0))
    assert res.success and b.calls == [('measured', None, 28.5, True)]
    assert b.enables[0] is True and b.enables[-1] is False   # classifier only meanwhile


def test_mission_first_goal_on_the_floor_case_uses_zero():
    b = _bridge('PISO')
    assert b.execute_pick(_Goal(level=1)).success
    assert b.calls == [('measured', None, 0.0, True)]
    assert b.enables[-1] is False


def test_no_stable_case_fails_without_moving():
    b = _bridge(None, case_wait=0.2)
    res = b.execute_pick(_Goal(level=0))
    assert not res.success and 'support case' in res.reason and b.calls == []
    b = _bridge('SIN_CLASIFICAR', case_wait=0.2)
    assert not b.execute_pick(_Goal(level=0)).success and b.calls == []


def test_the_trial_keeps_its_own_path():
    b = _bridge('RACK')
    g = _Goal(level=0, box_id='real_pick_trial')
    g.request.distance = 0.30
    assert b.execute_pick(g).success
    assert b.calls == [('floor', 0.30, None, None)]


def test_phase4_hand_off_and_the_fixed_gap_pick_put_the_forks_in_the_pallet():
    """pick_back no longer measures the face: from Phase 4's hand-off (fork tips
    dock_handoff_gap from the face) it drives fixed_pallet_gap_m + insertion_depth_m.
    The forks must end inside the pallet (4 to 10 cm), and the drive is 17.5 cm
    (10 + 7.5) as set on the real arena (18.5 went 1 cm too deep)."""
    import yaml
    from main_ros.manipulation.control_forklift.pick_geometry import PickConfig
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config')
    cfg = PickConfig.load(os.path.join(here, 'forklift', 'pick_real_10cm_classical_trial.json'))
    restock = yaml.safe_load(open(os.path.join(here, 'restock.yaml')))['restock']
    drive = cfg.fixed_pallet_gap_m + cfg.insertion_depth_m
    inside = drive - restock['dock_handoff_gap']
    assert abs(drive - 0.175) < 1e-6 and 0.04 <= inside <= 0.10
    assert abs(restock['robot_front_x'] - cfg.fork_reach_m) < 0.005
    # with the new battery the lift reaches its goals: every case ends near 5 cm
    # (floor), 50 mm (rack: 28.5 + 21.5) and 90 mm (platform: 60 + 30), all under the
    # lift's 112.95 mm limit (118 was refused: "Altura fuera de 0..112.95 mm")
    ends = {c: cfg.camera_case_heights_mm[c] + cfg.camera_case_lift_travel_mm[c]
            for c in cfg.camera_case_heights_mm}
    assert ends == {'PISO': 50.0, 'RACK': 50.0, 'PLATAFORMA': 90.0}
    assert max(ends.values()) < 112.95


def test_a_lift_in_fault_fails_the_pick_at_once():
    b = _bridge('PISO')
    b.status = {'lift': 'FAULT: Falla FPGA: encoder sin avance; encoder=-1438'}
    res = b.execute_pick(_Goal(level=0))
    assert not res.success and 'FAULT' in res.reason and b.calls == []


def _lowering_bridge(height, refuse_zero=False, move=True):
    """A bridge on a fake lift: goals > 0 are taken (GOAL_SENT, then the forks move to
    the goal and ARRIVED); a 0 mm goal is refused with WAIT_SWITCH_DATA when
    refuse_zero (no fresh D3/D5, run of 2026-12-07), else taken like the others."""
    import threading
    b = _bridge('PISO')
    _import_bridge().Float64 = lambda data=0.0: types.SimpleNamespace(data=data)
    lift = {'h': height, 'sent': []}

    def publish(msg):
        lift['sent'].append(msg.data)
        if msg.data == 0.0 and refuse_zero:
            b.on_lift_state(types.SimpleNamespace(data='WAIT_SWITCH_DATA: esperando D3/D5 recientes'))
            return
        b.on_lift_state(types.SimpleNamespace(data=f'GOAL_SENT {msg.data:.2f} mm'))
        if move:
            lift['h'] = msg.data + 1.0
            b.on_lift_state(types.SimpleNamespace(data='ARRIVED'))
    pub = types.SimpleNamespace(get_subscription_count=lambda: 1, publish=publish)
    b.create_publisher = lambda *a, **k: pub
    b.destroy_publisher = lambda p: None
    b.feedback = lambda *a: None
    b.get_logger = lambda: types.SimpleNamespace(info=lambda *_: None)
    b.now_s = time.monotonic
    b.set_down_mm, b.set_down_settle, b.set_down_timeout = 0.0, 0.0, 8.0
    b.set_down_ok_mm, b.set_down_approach_mm, b.switch_retry_s = 8.0, 3.0, 1.5
    b.status = {'lift': '', 'lift_ack': False}
    b.height = (height, time.monotonic())

    def keep_fresh():                       # forklift_operate keeps publishing the height
        while not getattr(b, '_stop', False):
            b.height = (lift['h'], time.monotonic())
            time.sleep(0.05)
    threading.Thread(target=keep_fresh, daemon=True).start()
    return b, types.SimpleNamespace(is_cancel_requested=False), lift


def test_set_down_goes_to_3_mm_then_the_bottom_switch():
    b, gh, lift = _lowering_bridge(46.8)
    ok, reason, canceled = b.lower(gh)
    b._stop = True
    assert ok and lift['sent'][:2] == [3.0, 0.0]


def test_set_down_ends_at_the_bottom_when_the_zero_goal_is_refused():
    """The run of 2026-12-07: the 0 mm goal answered WAIT_SWITCH_DATA and the box stayed
    up. Now the 3 mm goal brings the forks down first; down is down."""
    b, gh, lift = _lowering_bridge(46.8, refuse_zero=True)
    ok, reason, canceled = b.lower(gh)
    b._stop = True
    assert ok and lift['h'] <= 8.0 and lift['sent'].count(0.0) >= 2


def test_set_down_still_fails_with_the_forks_up_and_says_why():
    b, gh, lift = _lowering_bridge(45.0, move=False)
    b.set_down_timeout = 2.0
    ok, reason, _ = b.lower(gh)
    b._stop = True
    assert not ok and '45.0 mm' in reason


def test_set_down_at_the_bottom_counts_though_operate_says_goal_not_reached():
    """Run of 2026-12-07 18:13: the 2 mm goal stopped at 0 counts ("meta=28, posición=0",
    GOAL_NOT_REACHED), the height topic was not fresh, and the box set down was read as
    a failure: the robot drove back into the trailer. Now the counts say it is down."""
    b, gh, lift = _lowering_bridge(46.8, move=False)
    b._stop = True                                   # no height topic at all
    b.height = (None, 0.0)
    b.set_down_mm, b.set_down_timeout = 2.0, 3.0
    pub = b.create_publisher()

    def publish(msg):
        lift['sent'].append(msg.data)
        b.on_lift_state(types.SimpleNamespace(data='GOAL_SENT 2.00 mm (28 cuentas; ventana 20 cuentas)'))
        b.on_lift_state(types.SimpleNamespace(data=(
            'GOAL_NOT_REACHED: Motor detenido fuera de la tolerancia de llegada: meta=28, '
            'posición=0, error=28 cuentas, aceptado=20 cuentas')))
    pub.publish = publish
    ok, reason, _ = b.lower(gh)
    assert ok, reason


def test_set_down_stopped_high_still_fails():
    b, gh, lift = _lowering_bridge(46.8, move=False)
    b._stop = True
    b.height = (None, 0.0)
    b.set_down_mm, b.set_down_timeout = 2.0, 3.0
    pub = b.create_publisher()

    def publish(msg):
        b.on_lift_state(types.SimpleNamespace(data='GOAL_SENT 2.00 mm (28 cuentas; ventana 20 cuentas)'))
        b.on_lift_state(types.SimpleNamespace(data=(
            'GOAL_NOT_REACHED: Encoder sin avance durante 0.5 s: meta=2.0 mm, objetivo=28, '
            'encoder=500, error=472 cuentas')))
    pub.publish = publish
    ok, reason, _ = b.lower(gh)
    assert not ok and 'GOAL_NOT_REACHED' in reason
