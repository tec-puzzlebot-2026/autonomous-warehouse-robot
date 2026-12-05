"""pick_back's unsticking: when the base is commanded but stands still (Isaac Sim's
wheels lose grip with nothing touching), short pushes in the same direction free it,
never past the distance left, and the pick aborts only after MAX_KICKS pushes.
No ROS needed: the node object is built without __init__."""
# Author: Raymundo Gomez

from unittest import mock

from test_pick_back_ir import _pick_back


def node():
    pb = _pick_back()
    n = pb.PhysicalPickBack.__new__(pb.PhysicalPickBack)
    n.clock = 0.
    n._now = lambda: n.clock
    n.sent, n.aborted = [], []
    n.drive_command = lambda linear=0., angular=0.: n.sent.append((linear, angular))
    n.abort = lambda reason: n.aborted.append(reason)
    n.get_logger = lambda: mock.MagicMock()
    n.phase = 'regresando'
    n.stall_since, n.kick_until, n.kicks = None, 0., 0
    return pb, n


def run(n, seconds, linear, speed, room, dt=.05):
    t_end = n.clock + seconds
    while n.clock < t_end and not n.aborted:
        n.drive_unstuck(linear, 0., speed, room)
        n.clock += dt


def test_moving_base_gets_the_plain_command():
    pb, n = node()
    run(n, 3., -.05, -.05, .12)
    assert n.kicks == 0 and all(lin == -.05 for lin, _ in n.sent)


def test_a_stalled_base_gets_pushed_in_the_same_direction():
    pb, n = node()
    run(n, pb.STALL_S + .2, -.05, 0., .12)
    assert n.kicks == 1
    assert min(lin for lin, _ in n.sent) == -pb.KICK_SPEED_MPS


def test_a_push_never_goes_past_the_distance_left():
    pb, n = node()
    run(n, pb.STALL_S + .2, .04, 0., .01)        # 1 cm left
    pushes = [lin for lin, _ in n.sent if lin > .04]
    assert all(lin * pb.KICK_S <= .01 + 1e-9 for lin in pushes)


def test_turning_wiggle_only_from_the_third_push_and_alternating():
    pb, n = node()
    run(n, 4 * (pb.STALL_S + pb.KICK_S) + .5, -.05, 0., .12)
    turns = sorted({round(ang, 3) for _, ang in n.sent})
    assert turns == [-pb.KICK_TURN_RADPS, 0., pb.KICK_TURN_RADPS]


def test_aborts_after_max_kicks_without_moving():
    pb, n = node()
    run(n, (pb.MAX_KICKS + 2) * (pb.STALL_S + pb.KICK_S), -.05, 0., .12)
    assert n.kicks == pb.MAX_KICKS and len(n.aborted) == 1
    assert 'empujes' in n.aborted[0]


def test_moving_again_cancels_the_push():
    pb, n = node()
    run(n, pb.STALL_S + .1, -.05, 0., .12)
    assert n.kicks == 1
    n.sent.clear()
    run(n, 1., -.05, -.05, .12)                  # the push worked: it moves
    assert all(lin == -.05 for lin, _ in n.sent)


def test_an_insertion_stall_reports_where_the_tips_stand():
    pb, n = node()
    n.phase = 'insertando'
    n.cfg = mock.MagicMock(fork_reach_m=.1799)
    n.target_forward, n.target_lateral, n.travel = .296, -.003, .1191
    run(n, (pb.MAX_KICKS + 2) * (pb.STALL_S + pb.KICK_S), .06, 0., .082)
    assert len(n.aborted) == 1 and 'empujes' in n.aborted[0]
    assert 'puntas +3 mm de la cara' in n.aborted[0] and 'lateral RGB -3 mm' in n.aborted[0]


def test_a_retreat_stall_has_no_tip_note():
    pb, n = node()
    assert n.stall_note() == ''
