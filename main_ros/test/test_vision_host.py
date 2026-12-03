"""vision_gpu's command line (no ROS needed): <node>:<parameter>:=<value> and
all:<parameter>:=<value>, values read as YAML like ros2's -p.

Run:  cd main_ros && python3 -m pytest test/test_vision_host.py -v
"""
# Author: Raymundo Gomez

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from main_ros.vision.vision_host import node_kind, parse_args  # noqa: E402


def test_per_node_and_common_parameters():
    specs = parse_args(['logo_detector:model:=/m/logos.engine', 'logo_detector:max_rate_hz:=2.0',
                        'box_far:model:=/m/far.engine', 'box_far:enabled:=false',
                        'all:image_topic:=/camera/image_rect', 'all:use_sim_time:=false'])
    assert list(specs) == ['logo_detector', 'box_far']          # order kept
    assert specs['logo_detector'] == {'model': '/m/logos.engine', 'max_rate_hz': 2.0,
                                      'image_topic': '/camera/image_rect',
                                      'use_sim_time': False}
    assert specs['box_far']['enabled'] is False


def test_node_value_wins_over_all():
    specs = parse_args(['all:max_rate_hz:=5.0', 'box_far:max_rate_hz:=1.0', 'box_far:model:=a'])
    assert specs['box_far']['max_rate_hz'] == 1.0


def test_value_types_follow_yaml():
    p = parse_args(['b:min_conf:=0.45', 'b:hsv_lower:=[8, 27, 55]', 'b:settings:='])['b']
    assert p == {'min_conf': 0.45, 'hsv_lower': [8, 27, 55], 'settings': ''}


@pytest.mark.parametrize('bad', [['box_far'], ['box_far:=x'], [':model:=x'], ['all:model:=x'], []])
def test_bad_arguments(bad):
    with pytest.raises(ValueError):
        parse_args(bad)


def test_kind_from_name_or_explicit():
    assert node_kind('logo_detector', {}) == 'logo'
    assert node_kind('box_far', {}) == 'box'
    p = {'kind': 'logo'}
    assert node_kind('signs', p) == 'logo' and 'kind' not in p
    with pytest.raises(ValueError):
        node_kind('x', {'kind': 'face'})
