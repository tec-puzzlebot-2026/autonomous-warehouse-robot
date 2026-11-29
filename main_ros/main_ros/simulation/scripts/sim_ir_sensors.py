"""
sim_ir_sensors.py — the forklift's two IR distance sensors in the Isaac warehouse sim
====================================================================================
OPTIONAL. The simulation's pick does not use the IR sensors (config/forklift/
pick_sim.json: carry_sensor "none", the lift reaching its height counts as the box
picked); the real robot does (carry_sensor "ir_cover"). Run this only to try that check
in the simulation, with carry_sensor "ir_cover" in pick_sim.json.

Started with Isaac Sim (permanent): add  --exec <path to this file>  to the command that
starts Isaac, e.g.

    ./isaac-sim.sh --exec <repo>/main_ros/main_ros/simulation/scripts/sim_ir_sensors.py

It waits until a stage with the robot is open and starts publishing on Play (and finds
the robot again when another stage is opened). By hand instead: run it once in the
Script Editor (Window > Script Editor). It publishes what forklift_operate publishes on
the robot, so pick_back's IR carry check (carry_sensor "ir_cover") works the same in the
simulation:

  forklift/ir1_state, forklift/ir2_state            std_msgs/String
      OK (12..80 cm), MENOR_12_CM (closer: the box on the forks covers it), MAYOR_RANGO
  forklift/ir1_distance_mm, forklift/ir2_distance_mm std_msgs/Float64   only when OK

Each sensor is a PhysX ray (three, 1.5 deg apart vertically: the Sharp sensor's cone)
from its mount on base_link (config/puzzlebot_forklift.urdf, forklift_ir_*_joint),
pointing forward; the robot's own parts are ignored. ir1 = left (+y), ir2 = right (-y).

Uses the rclpy that Isaac's ROS 2 bridge provides (the forklift bench sim does the same).
Run it again to restart it (the old subscription is removed first).
"""
# Author: Raymundo Gomez

import math

import carb
import omni.physx
import omni.usd
from pxr import Gf, Usd, UsdGeom

# ── settings ──────────────────────────────────────────────────────────────
BASE_LINK_NAME = 'base_link'        # the robot's base prim (found by name in the stage)
SENSORS = {                         # n: (x, y, z) on base_link [m], from the URDF
    1: (0.0933, 0.044, 0.0555),     # left
    2: (0.0933, -0.044, 0.0555),    # right
}
MIN_RANGE, MAX_RANGE = 0.12, 0.80   # m: forklift_operate's labels
RATE_HZ = 20.0                      # simulation time
SPREAD_DEG = 1.5                    # the extra rays above and below the axis

try:
    import rclpy
    from std_msgs.msg import Float64, String
except ImportError as exc:          # the ROS 2 bridge extension is not enabled
    raise RuntimeError('sim_ir_sensors: enable the Isaac ROS 2 bridge (rclpy)') from exc


def _find_base(stage):
    if stage is None:
        return None
    for prim in stage.Traverse():
        if prim.GetName() == BASE_LINK_NAME:
            return prim
    return None


def _robot_root(base):
    """The robot's top prim (the parent of base_link, or base_link itself): rays that hit
    anything under it are the robot's own parts."""
    parent = base.GetParent()
    return parent if parent and str(parent.GetPath()) != '/' else base


class SimIR:
    def __init__(self):
        self.base, self.own, self.view = None, '', None
        self.query = omni.physx.get_physx_scene_query_interface()
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node('sim_ir_sensors')
        self.pubs = {n: (self.node.create_publisher(String, f'forklift/ir{n}_state', 10),
                         self.node.create_publisher(Float64, f'forklift/ir{n}_distance_mm', 10))
                     for n in SENSORS}
        self.acc = 0.0
        self.sub = omni.physx.get_physx_interface().subscribe_physics_step_events(self.step)
        if not self._attach():
            print('sim_ir_sensors: waiting for a stage with the robot (starts on Play)')

    def _attach(self):
        """Find the robot in the stage that is open now (again after a new stage was
        opened): True when found."""
        base = _find_base(omni.usd.get_context().get_stage())
        if base is None:
            self.base = None
            return False
        self.base = base
        self.own = str(_robot_root(base).GetPath()) + '/'
        self.view = None
        try:
            from isaacsim.core.prims import XFormPrim
            self.view = XFormPrim(str(base.GetPath()))
        except Exception:            # noqa: BLE001 - older Isaac: USD transforms
            self.view = None
        carb.log_info(f'sim_ir_sensors: IR sensors on {base.GetPath()}')
        print(f'sim_ir_sensors: publishing forklift/ir1..2 from {base.GetPath()} '
              f'(robot parts under {self.own} ignored)')
        return True

    def close(self):
        self.sub = None
        try:
            self.node.destroy_node()
        except Exception:            # noqa: BLE001
            pass

    def _pose(self):
        """base_link -> world as a Gf.Matrix4d: from the simulation (Fabric) when Isaac's
        prim API is there (USD may not be updated while it plays), else from USD."""
        if self.view is not None:
            try:
                pos, quat = self.view.get_world_poses()
                (x, y, z), (w, qx, qy, qz) = [float(v) for v in pos[0]], \
                    [float(v) for v in quat[0]]
                m = Gf.Matrix4d(1.0)
                m.SetRotateOnly(Gf.Quatd(w, qx, qy, qz))
                m.SetTranslateOnly(Gf.Vec3d(x, y, z))
                return m
            except Exception:        # noqa: BLE001 - fall back to USD
                self.view = None
        xf = UsdGeom.Xformable(self.base)
        return xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())

    def _ray(self, origin, direction):
        nearest = math.inf

        def hit(h):
            nonlocal nearest
            if not (str(h.rigid_body).startswith(self.own) or
                    str(h.collision).startswith(self.own)):
                nearest = min(nearest, float(h.distance))
            return True
        self.query.raycast_all(origin, direction, MAX_RANGE + 0.05, hit)
        return nearest

    def step(self, dt):
        self.acc += dt
        if self.acc < 1.0 / RATE_HZ:
            return
        self.acc = 0.0
        if (self.base is None or not self.base.IsValid()) and not self._attach():
            return                   # no robot in this stage
        m = self._pose()
        rot = m.ExtractRotationMatrix()
        for n, (x, y, z) in SENSORS.items():
            origin = m.Transform(Gf.Vec3d(x, y, z))
            best = math.inf
            for a in (0.0, SPREAD_DEG, -SPREAD_DEG):
                r = math.radians(a)
                d = Gf.Vec3d(math.cos(r), 0.0, math.sin(r)) * rot   # row-vector convention
                d = d.GetNormalized()
                best = min(best, self._ray(tuple(origin), tuple(d)))
            state_pub, dist_pub = self.pubs[n]
            if best < MIN_RANGE:
                state_pub.publish(String(data='MENOR_12_CM'))
            elif best <= MAX_RANGE:
                state_pub.publish(String(data='OK'))
                dist_pub.publish(Float64(data=1000.0 * best))
            else:
                state_pub.publish(String(data='MAYOR_RANGO'))


# restart cleanly when the script is run again
try:
    _SIM_IR.close()                  # noqa: F821 - defined by an earlier run
except NameError:
    pass
_SIM_IR = SimIR()
