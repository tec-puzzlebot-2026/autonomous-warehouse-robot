"""Finding the Jetson from the laptop: jetson.local first (mDNS, quick tries), then the
fallback_ips of host_manager.yaml, then the last address that worked."""
# Author: Raymundo Gomez

from main_ros.control import host_manager as H


def setup(monkeypatch, tmp_path, answers, resolves=''):
    monkeypatch.setattr(H, 'ADDRESS_CACHE', str(tmp_path / 'robot_address'))
    monkeypatch.setattr(H, '_lookup', lambda host, timeout: resolves)
    monkeypatch.setattr(H, '_ssh_open', lambda ip, timeout=2.0: ip in answers)


def test_the_name_first(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path, {'10.1.1.5', '172.24.169.129'}, resolves='10.1.1.5')
    robot = {'ssh': 'puzzlebot@jetson.local', 'fallback_ips': ['172.24.169.129']}
    H.pin_robot_address(robot, log=lambda m: None)
    assert robot['ssh'] == 'puzzlebot@10.1.1.5'


def test_fallback_when_mdns_fails_then_remembered(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path, {'172.24.169.129'})
    robot = {'ssh': 'puzzlebot@jetson.local', 'fallback_ips': ['10.0.0.9', '172.24.169.129']}
    H.pin_robot_address(robot, log=lambda m: None)
    assert robot['ssh'] == 'puzzlebot@172.24.169.129'
    again = {'ssh': 'puzzlebot@jetson.local'}            # no fallbacks: the cached one
    H.pin_robot_address(again, log=lambda m: None)
    assert again['ssh'] == 'puzzlebot@172.24.169.129'


def test_nothing_answers_keeps_the_name(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path, set())
    robot = {'ssh': 'puzzlebot@jetson.local', 'fallback_ips': ['172.24.169.129']}
    logs = []
    H.pin_robot_address(robot, log=logs.append)
    assert robot['ssh'] == 'puzzlebot@jetson.local' and 'WARNING' in logs[-1]
