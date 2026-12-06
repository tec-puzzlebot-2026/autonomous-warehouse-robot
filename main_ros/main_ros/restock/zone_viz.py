"""
zone_viz.py — the ArUco zones as a Foxglove / RViz MarkerArray
================================================================
One square per zone (filled, translucent), its outline and its label. The drop zone
is green, every other ArUco zone blue. Each company's dock (the trailer opening to the
right of its logo) gets a square of its own colour inside the opening, labeled with
the company; an opening whose company is not known yet is grey, labeled "?". Published
latched, so Foxglove shows them as soon as it subscribes:

    /landmark_mapper/zones   live, while the map is being made and improved
    /restock/zones           the zones of the mission folder, during restocking
"""
# Author: Raymundo Gomez

import math

from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

from main_ros.restock.zones import DROP_ZONE

GREEN = (0.20, 0.80, 0.30)
BLUE = (0.20, 0.50, 0.95)
# one colour per company (none green or blue: those are the ArUco zones)
DOCK_COLORS = {'soriene': (1.00, 0.45, 0.10),      # orange
               'emezon': (0.70, 0.30, 0.95),       # purple
               'walnut': (0.95, 0.85, 0.15)}       # yellow
OTHER_DOCK = (0.90, 0.30, 0.55)                    # pink: a company not in the table
UNKNOWN_DOCK = (0.60, 0.60, 0.60)                  # grey: an opening not named yet


def _color(m, rgb, a):
    m.color.r, m.color.g, m.color.b, m.color.a = float(rgb[0]), float(rgb[1]), float(rgb[2]), a


def zone_markers(zones, stamp, frame='map', ns='zones', docks=(), openings=()):
    """MarkerArray for [Zone] (and [Dock], [unnamed openings]): DELETEALL first, so
    zones and docks that disappeared go away."""
    arr = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)
    for i, z in enumerate(zones):
        rgb = GREEN if z.label == DROP_ZONE else BLUE
        name = 'DROP ZONE' if z.label == DROP_ZONE else z.label
        _square(arr, ns, i, z.center, z.yaw, z.size, z.size, rgb, z.corners,
                f'{name} (ArUco {z.marker_id})', frame, stamp)
    named = [(d, d.company.upper(), DOCK_COLORS.get(d.company, OTHER_DOCK)) for d in docks]
    named += [(o, '?', UNKNOWN_DOCK) for o in openings]
    for i, (d, label, rgb) in enumerate(named):
        center, yaw, side = dock_square(d)
        corners = _corners(center, yaw, side, side)
        _square(arr, ns + '/dock', i, center, yaw, side, side, rgb, corners,
                label + ('' if label == '?' else ' dock'), frame, stamp)
    return arr


def dock_square(dock):
    """(center, yaw, side) of a dock's square: as wide as its opening, just inside the
    mouth (where the box is set down)."""
    th = dock.entrance[2]
    mouth = (0.5 * (dock.entrance[0] + dock.inside[0]), 0.5 * (dock.entrance[1] + dock.inside[1]))
    side = max(0.15, min(float(dock.width), 0.8))
    center = (mouth[0] + 0.5 * side * math.cos(th), mouth[1] + 0.5 * side * math.sin(th))
    return center, th, side


def _corners(center, yaw, sx, sy):
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for a, b in ((sx, sy), (-sx, sy), (-sx, -sy), (sx, -sy)):
        a, b = 0.5 * a, 0.5 * b
        out.append((center[0] + c * a - s * b, center[1] + s * a + c * b))
    return out


def _square(arr, ns, i, center, yaw, sx, sy, rgb, corners, text_str, frame, stamp):
    fill = Marker()
    fill.header.frame_id, fill.header.stamp = frame, stamp
    fill.ns, fill.id, fill.type, fill.action = ns + '/area', i, Marker.CUBE, Marker.ADD
    fill.pose.position.x, fill.pose.position.y, fill.pose.position.z = \
        float(center[0]), float(center[1]), 0.005
    fill.pose.orientation.z, fill.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    fill.scale.x, fill.scale.y = float(sx), float(sy)
    fill.scale.z = 0.01
    _color(fill, rgb, 0.35)
    arr.markers.append(fill)

    edge = Marker()
    edge.header.frame_id, edge.header.stamp = frame, stamp
    edge.ns, edge.id, edge.type, edge.action = ns + '/edge', i, Marker.LINE_STRIP, Marker.ADD
    edge.pose.orientation.w = 1.0
    edge.scale.x = 0.03
    for x, y in list(corners) + [corners[0]]:
        edge.points.append(Point(x=float(x), y=float(y), z=0.02))
    _color(edge, rgb, 1.0)
    arr.markers.append(edge)

    text = Marker()
    text.header.frame_id, text.header.stamp = frame, stamp
    text.ns, text.id, text.type, text.action = ns + '/label', i, Marker.TEXT_VIEW_FACING, \
        Marker.ADD
    text.pose.position.x, text.pose.position.y, text.pose.position.z = \
        float(center[0]), float(center[1]), 0.3
    text.pose.orientation.w = 1.0
    text.scale.z = 0.18
    text.text = text_str
    _color(text, (1.0, 1.0, 1.0), 1.0)
    arr.markers.append(text)
