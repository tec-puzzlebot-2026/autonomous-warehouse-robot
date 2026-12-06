"""The deployed ZERO_BY_SWITCH bitstream publishes D3/D5 status frames."""

from main_ros.manipulation.control_forklift.protocol import (
    BottomSwitch, BottomSwitchD5, Parser, completed_zero_at_switch,
)


def test_dual_switch_frames_parse_across_uart_chunks():
    parser = Parser()
    assert parser.feed(b'=1\n>') == [BottomSwitch(True, True)]
    assert parser.feed(b'0\n=F\n>F\n') == [
        BottomSwitchD5(True, False),
        BottomSwitch(False, None),
        BottomSwitchD5(False, None),
    ]


def test_invalid_switch_frame_never_becomes_a_pressed_switch():
    parser = Parser()
    assert parser.feed(b'=2\n>Y\n=1extra\n') == []


def test_fast_zero_completes_with_post_command_switch_and_encoder_evidence():
    assert completed_zero_at_switch(10.4, 10.0, 10.3, 10.3, 0,
                                    10.35, False, 10.35, True, False, False)


def test_fast_zero_rejects_old_or_inconsistent_evidence():
    sample = dict(now=10.4, sent_at=10.0, raw_at=10.3,
                  relative_at=10.3, relative=0, d3_at=10.35,
                  d3_pressed=False, d5_at=10.35, d5_pressed=True,
                  moving=False, busy=False)
    for change in (dict(raw_at=9.9), dict(relative_at=9.9),
                   dict(d5_at=9.9), dict(d5_at=10.1), dict(relative=1),
                   dict(d5_pressed=False), dict(moving=True), dict(busy=True)):
        assert not completed_zero_at_switch(**dict(sample, **change))
