"""pick_back: a lift that stalls under the box just below its lifting goal (run of
2026-12-07: 503 and 530 of 555 counts, 4.7 and 2.3 mm short of 50 mm) counts as lifted
with lift_stall_accept_mm; far short (253 counts on the rack) or a FAULT still aborts."""
# Author: Raymundo Gomez

import types

from test_pick_back_ir import Msg, node

NEAR = ('GOAL_NOT_REACHED: Encoder sin avance durante 0.5 s: meta=50.0 mm, objetivo=555, '
        'encoder=503, error=52 cuentas; admite una nueva meta')
FAR = ('GOAL_NOT_REACHED: Encoder sin avance durante 0.5 s: meta=78.5 mm, objetivo=844, '
       'encoder=591, error=253 cuentas; admite una nueva meta')
FAULT = 'FAULT: Falla FPGA: encoder sin avance durante 0.5 s; meta=0.0 mm, objetivo=0, encoder=-1438'


def lifting(accept=8.0):
    o, clock = node()
    o.cfg = types.SimpleNamespace(lift_stall_accept_mm=accept, lift_tolerance_mm=3.0,
                                  carry_sensor='none')
    o.get_logger = lambda: types.SimpleNamespace(warn=lambda *_: None)
    o.phase, o.lift_goal, o.lift_ack, o.lift_stall_ok = 'levantando', 50.0, True, False
    o.lift_sent_seq = 0
    return o, clock


def test_a_stall_just_below_the_goal_counts_as_lifted():
    o, clock = lifting()
    o.receive('lift_state', Msg(NEAR))
    assert o.aborted is None and o.lift_stall_ok
    clock['t'] += 0.1
    o.receive('lift_state', Msg('READY_STOPPED'))
    o.receive('height', Msg(45.3))
    assert o.lift_arrived()


def test_far_below_the_goal_or_a_fault_still_aborts():
    o, _ = lifting()
    o.lift_goal = 78.5
    o.receive('lift_state', Msg(FAR))
    assert o.aborted and 'GOAL_NOT_REACHED' in o.aborted
    o, _ = lifting()
    o.receive('lift_state', Msg(NEAR))
    o.receive('lift_state', Msg(FAULT))           # accepted stall, then a real fault
    assert o.aborted and 'FAULT' in o.aborted


def test_without_the_setting_every_stall_aborts_as_before():
    o, _ = lifting(accept=0.0)
    o.receive('lift_state', Msg(NEAR))
    assert o.aborted and 'GOAL_NOT_REACHED' in o.aborted


def test_the_real_config_accepts_8_mm():
    import os
    from main_ros.manipulation.control_forklift.pick_geometry import PickConfig
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'forklift')
    cfg = PickConfig.load(os.path.join(here, 'pick_real_10cm_classical_trial.json'))
    assert cfg.lift_stall_accept_mm == 8.0


RACK = ('GOAL_NOT_REACHED: Encoder sin avance durante 0.5 s: meta=86.5 mm, objetivo=919, '
        'encoder=492, error=427 cuentas; admite una nueva meta')


def test_from_a_rack_a_stall_that_lifted_the_box_12_mm_or_more_counts():
    """Run of 2026-12-07 16:20: inserted at 28.5 mm, the lift stalled at ~46 mm under the
    box (17.8 mm up): the box is off the rack, the pick goes on."""
    o, clock = lifting()
    o.cfg.lift_stall_min_rise_mm = 12.0
    o.insert_height_mm, o.lift_goal = 28.5, 86.5
    o.receive('lift_state', Msg(RACK))
    assert o.aborted is None and o.lift_stall_ok and abs(o.lift_stall_mm - 46.3) < 0.2
    clock['t'] += 0.1
    o.receive('lift_state', Msg('READY_STOPPED'))
    o.receive('height', Msg(46.0))
    assert o.lift_arrived()


def test_a_stall_barely_above_the_insertion_still_aborts():
    o, _ = lifting()
    o.cfg.lift_stall_min_rise_mm = 12.0
    o.insert_height_mm, o.lift_goal = 45.0, 98.0       # ~7.5 mm up only
    o.receive('lift_state', Msg(RACK.replace('meta=86.5', 'meta=98.0')))
    assert o.aborted and 'GOAL_NOT_REACHED' in o.aborted


def test_the_real_config_keeps_the_rack_stall_rule():
    import os
    from main_ros.manipulation.control_forklift.pick_geometry import PickConfig
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'forklift')
    cfg = PickConfig.load(os.path.join(here, 'pick_real_10cm_classical_trial.json'))
    assert cfg.camera_case_heights_mm['PISO'] == 0.0 and cfg.lift_stall_min_rise_mm == 12.0


def test_arrived_counts_with_the_height_a_few_mm_off_after_a_rezero():
    """Second tries of 2026-12-07: ARRIVED at the insertion goal, pick_back timed out in
    ajustando_altura. ARRIVED (operate's own window) with the height <= 8 mm off is in."""
    o, clock = lifting()
    o.phase, o.lift_goal, o.lift_ack = 'ajustando_altura', 28.5, True
    o.lift_sent_seq = o.seq
    clock['t'] += 0.1
    o.receive('lift_state', Msg('ARRIVED'))
    o.receive('height', Msg(24.0))                    # 4.5 mm off
    assert o.lift_arrived()
    o.receive('height', Msg(18.0))                    # 10.5 mm off: no
    assert not o.lift_arrived()
