"""The box's QR code is read again from close up: at the pre-pose an unread code decides
nothing yet; while rolling in and during the pick, the largest code near the middle of
the image votes; only after the pick does an unread box take the no_qr_company fallback."""
# Author: Raymundo Gomez

from types import SimpleNamespace

from main_ros.restock import restock_core as RC


def core(msgs=()):
    c = RC.RestockCore.__new__(RC.RestockCore)
    c.s = RC.RestockSettings()
    c.box = RC.Box(id='box_02', x=1.0, y=1.0, level=1)
    c.dock = c._new_dock()
    c.ph = {'look_from': 0.0}
    c.events = []
    c._event = c.events.append
    c.p = SimpleNamespace(messages=lambda stream, since: list(msgs) if stream == 'qr' else [])
    return c


def code(text, u0, u1):
    return {'text': text, 'corners': [[u0, 200], [u1, 200], [u1, 260], [u0, 260]]}


def test_pre_pose_without_a_read_decides_nothing():
    c = core()
    c._read_company(final=False)
    assert c.box.company is None
    assert any('from closer' in e for e in c.events)


def test_the_centred_largest_code_votes():
    frame = {'frame': [640, 480], 'codes': [code('emezon', 280, 380),     # ours, centred
                                            code('soriene', 10, 60)]}     # a neighbour
    c = core([(1.0, frame), (1.1, frame)])
    assert c._close_qr_votes() == 2
    assert c.dock['qr'] == {'emezon': 2}
    c._read_company()
    assert c.box.company == 'emezon'


def test_a_code_off_to_the_side_does_not_vote():
    c = core([(1.0, {'frame': [640, 480], 'codes': [code('soriene', 10, 60)]})])
    assert c._close_qr_votes() == 0 and c.dock['qr'] == {}


def test_still_unread_after_the_pick_takes_the_fallback():
    c = core()
    c._read_company(final=True)
    assert c.box.company == c.s.no_qr_company
