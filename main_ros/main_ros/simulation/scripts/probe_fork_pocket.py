"""Live fork-in-pocket probe for the GUI warehouse: where the fork tines stand inside the
nearest pallet, and what they touch.

Run from Isaac Sim's Script Editor:

  1. Timeline STOPPED, the warehouse open:
       import runpy; runpy.run_path('<scripts folder>/probe_fork_pocket.py')
     This applies PhysxContactReportAPI to the fork carriage on the SESSION layer
     (Ctrl+S does not save it) and subscribes to the contact reports.
  2. Press Play and run the mission. Every 0.1 s (wall clock) a row goes to
     ~/forklift_diagnostics/pocket_<time>.csv; every new collider the forks touch is
     printed to the console with its impulse.
  3. stop_fork_probe() in the Script Editor (or stop the timeline) closes the CSV.

Columns (millimetres, degrees; box frame = the nearest pallet's body frame):
  depth_mm      how far the tine tips are past the pallet face they entered from
                (negative: still in front of it)
  top_room_mm   crossbar underside - tine top    (< 0: the tines are in the crossbars)
  bottom_mm     tine bottom - pallet bottom      (the pallet bottom rests on the shelf)
  lateral_mm    smallest gap between a tine and a runner (< 0: a tine is in a runner)
  pitch/roll    of the robot's articulation root; lift_mm = both slide joints
  contacts      colliders the fork carriage touched since the previous row
                (name:impulse N*s)
A stall with depth_mm about 0 and top_room_mm or lateral_mm <= 0 is the forks meeting
the pallet; a stall deep inside with positive rooms is traction.

Read-only apart from the session-layer contact-report API. Written against the Isaac
Sim 4.x Python API (omni.physics.tensors, omni.physx contact reports) and checked only
for syntax: the GUI runtime was not available when it was written.
"""
import builtins
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.physics.tensors as tensors
import omni.timeline
import omni.usd
from omni.physx import get_physx_simulation_interface
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

CARRIAGE = globals().get('CARRIAGE_LINK', 'forklift_fork_carriage_link')
LIFT_JOINTS = ('forklift_mast_slide_joint', 'forklift_fork_slide_joint')
NEAR_M = 0.45            # a pallet farther than this from the tine tips is not reported
PERIOD_S = 0.1


def stop_fork_probe():
    active = getattr(builtins, '_fork_pocket_probe', None)
    if active:
        active.close()
        builtins._fork_pocket_probe = None


def _corners(prim, frame_prim, cache):
    """The 8 corners of a Cube collider in frame_prim's frame (authored poses)."""
    rel, _ = cache.ComputeRelativeTransform(prim, frame_prim)
    h = 0.5 * float(prim.GetAttribute('size').Get() or 1.0)
    return np.array([list(rel.Transform(Gf.Vec3d(x, y, z)))
                     for x in (-h, h) for y in (-h, h) for z in (-h, h)])


def _matrix(pose):
    """4x4 from a tensors pose (x, y, z, qx, qy, qz, qw)."""
    x, y, z, qx, qy, qz, qw = map(float, pose[:7])
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                 [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                 [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]]
    m[:3, 3] = (x, y, z)
    return m


def _apply(m, pts):
    return pts @ m[:3, :3].T + m[:3, 3]


class Pallet:
    """A cargo body: its runners (patin_*) and crossbars (travesano_*) in its frame."""

    def __init__(self, body, cache):
        self.path = str(body.GetPath())
        runners, bars = [], []
        for p in Usd.PrimRange(body):
            if p.GetTypeName() != 'Cube' or not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if p.GetName().startswith('patin'):
                runners.append(_corners(p, body, cache))
            elif p.GetName().startswith('travesano'):
                bars.append(_corners(p, body, cache))
        if len(runners) < 2:
            raise ValueError('no runners')
        span = np.ptp(np.vstack(runners), axis=0)
        # pockets run along the runners' long axis (a); the tines sit side by side along b
        self.a = 0 if np.ptp(runners[0][:, 0]) > np.ptp(runners[0][:, 1]) else 1
        self.b = 1 - self.a
        allr = np.vstack(runners)
        self.lo, self.hi = allr[:, self.a].min(), allr[:, self.a].max()
        self.bottom = allr[:, 2].min()
        self.bar_under = min(c[:, 2].min() for c in bars) if bars else allr[:, 2].max()
        self.runners = [(c[:, self.b].min(), c[:, self.b].max()) for c in runners]
        self.span = span
        self.view = None


class Probe:
    def __init__(self):
        self.timeline = omni.timeline.get_timeline_interface()
        if self.timeline.is_playing():
            raise RuntimeError('Stop the timeline first: the contact-report API must be '
                               'applied before Play')
        self.stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.XformCache()
        links = [p for p in self.stage.Traverse()
                 if p.GetName() == CARRIAGE and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(links) != 1:
            raise RuntimeError(f'expected one {CARRIAGE}, found {len(links)}')
        self.link = links[0]
        self.link_path = str(self.link.GetPath())
        root = self.link.GetParent()
        while root and not root.HasAPI(UsdPhysics.ArticulationRootAPI):
            root = root.GetParent()
        if not root:
            # the root API may sit on a link: take the robot prim that holds the carriage
            root = self.link.GetParent()
        self.root_path = str(root.GetPath())
        tines = []
        for p in Usd.PrimRange(self.link):
            if p.GetTypeName() == 'Cube' and p.HasAPI(UsdPhysics.CollisionAPI):
                c = _corners(p, self.link, cache)
                dims = sorted(np.ptp(c, axis=0))
                if dims[2] >= 0.05 and dims[2] >= 5 * dims[1]:   # long and thin: a tine
                    tines.append(c)
        if len(tines) != 2:
            raise RuntimeError(f'expected two tine colliders under {self.link_path}, '
                               f'found {len(tines)}')
        self.tines = tines
        self.pallets = []
        for p in self.stage.Traverse():
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and any(
                    q.GetName().startswith('patin') for q in Usd.PrimRange(p)):
                try:
                    self.pallets.append(Pallet(p, cache))
                except ValueError:
                    pass
        if not self.pallets:
            raise RuntimeError('no cargo bodies with patin_* colliders found')
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            api = PhysxSchema.PhysxContactReportAPI.Apply(self.link)
            api.CreateThresholdAttr().Set(0.0)
        self.contacts = {}
        self.contact_sub = get_physx_simulation_interface().subscribe_contact_report_events(
            self.on_contacts)
        folder = Path.home() / 'forklift_diagnostics'
        folder.mkdir(exist_ok=True)
        self.csv_path = folder / ('pocket_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv')
        self.file = self.csv_path.open('w', newline='', buffering=1)
        self.out = csv.writer(self.file)
        self.out.writerow(['wall_s', 'sim_s', 'pallet', 'depth_mm', 'top_room_mm', 'bottom_mm',
                           'lateral_mm', 'pitch_deg', 'roll_deg', 'lift_mm', 'contacts'])
        self.sim_view = self.art = None
        self.last = -math.inf
        self.seen = set()
        self.sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self.update, name='fork_pocket_probe')
        print(f'fork probe armed: {self.link_path}, {len(self.pallets)} pallets, '
              f'CSV {self.csv_path}. Press Play.')

    def close(self):
        self.sub = self.contact_sub = None
        if not self.file.closed:
            self.file.close()
            print(f'fork probe saved: {self.csv_path}')

    def on_contacts(self, headers, data, *_):
        for h in headers:
            a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
            a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if a0 == self.link_path:
                other = str(PhysicsSchemaTools.intToSdfPath(h.collider1))
            elif a1 == self.link_path:
                other = str(PhysicsSchemaTools.intToSdfPath(h.collider0))
            else:
                continue
            impulse = 0.0
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                v = data[i].impulse
                impulse += math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            self.contacts[other] = self.contacts.get(other, 0.0) + impulse
            if other not in self.seen:
                self.seen.add(other)
                print(f'fork contact: {other} (impulse {impulse:.4f} N*s)')

    def _views(self):
        view = tensors.create_simulation_view('numpy')
        view.set_subspace_roots('/')
        art = view.create_articulation_view(self.root_path)
        meta = art.shared_metatype
        self.link_i = list(meta.link_names).index(CARRIAGE)
        dofs = list(meta.dof_names)
        self.lift_i = [dofs.index(n) for n in LIFT_JOINTS if n in dofs]
        for p in self.pallets:
            p.view = view.create_rigid_body_view(p.path)
        self.sim_view, self.art = view, art

    def update(self, _event):
        if not self.timeline.is_playing():
            if self.art is not None:
                self.close()
            return
        wall = time.monotonic()
        if wall - self.last < PERIOD_S:
            return
        self.last = wall
        try:
            if self.art is None:
                self._views()
            link = _matrix(self.art.get_link_transforms()[0][self.link_i])
            root = self.art.get_root_transforms()[0]
            x, y, z, w = map(float, root[3:7])
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
            roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
            q = self.art.get_dof_positions()[0]
            lift = 1000.0 * sum(float(q[i]) for i in self.lift_i)
            tines_w = [_apply(link, t) for t in self.tines]
            tip = np.vstack(tines_w).mean(axis=0)
            best, inv = None, None
            for p in self.pallets:
                m = _matrix(p.view.get_transforms()[0])
                d = np.linalg.norm(m[:2, 3] - tip[:2])
                if d < NEAR_M and (best is None or d < best[0]):
                    best, inv = (d, p), np.linalg.inv(m)
            row = [round(wall, 3), round(self.timeline.get_current_time(), 3)]
            if best is None:
                row += ['', '', '', '', '']
            else:
                p = best[1]
                local = [_apply(inv, t) for t in tines_w]
                base = _apply(inv, link[:3, 3][None, :])[0][p.a]
                pts = np.vstack(local)
                if base < 0.5 * (p.lo + p.hi):
                    depth = pts[:, p.a].max() - p.lo
                else:
                    depth = p.hi - pts[:, p.a].min()
                top_room = p.bar_under - pts[:, 2].max()
                bottom = pts[:, 2].min() - p.bottom
                lateral = min(max(r0 - t[:, p.b].max(), t[:, p.b].min() - r1)
                              for t in local for r0, r1 in p.runners)
                row += [p.path.rsplit('/', 2)[-2] + '/' + p.path.rsplit('/', 1)[-1],
                        round(1000 * depth, 1), round(1000 * top_room, 1),
                        round(1000 * bottom, 1), round(1000 * lateral, 1)]
            touched = ';'.join(f'{k.rsplit("/", 1)[-1]}:{v:.4f}'
                               for k, v in sorted(self.contacts.items()))
            self.contacts = {}
            self.out.writerow(row + [round(pitch, 3), round(roll, 3), round(lift, 2), touched])
        except Exception as exc:          # views not ready on the first frames: retry
            if self.art is not None:
                print('fork probe stopped:', repr(exc))
                self.close()
            else:
                self.sim_view = self.art = None


stop_fork_probe()
builtins._fork_pocket_probe = Probe()
builtins.stop_fork_probe = stop_fork_probe
