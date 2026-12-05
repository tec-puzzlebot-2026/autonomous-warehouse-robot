"""Read-only live PhysX wheel/lift monitor for the GUI warehouse.

Run from Isaac Sim Script Editor while PLAYING. Writes a timestamped CSV in
~/forklift_diagnostics. Uses the real drive targets, not just ROS commands.
Set WAKE_ON_STALL=True only for a separate A/B run (experimental, changes physics).
Run stop_forklift_monitor() from the Script Editor to close it, or stop timeline.
"""
import builtins
import csv
import math
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
import omni.physics.tensors as tensors
from omni.physx import get_physx_simulation_interface
from pxr import PhysicsSchemaTools, UsdPhysics, UsdUtils

WAKE = bool(globals().get('WAKE_ON_STALL', False))
ARTICULATION_PATH = globals().get('ARTICULATION_PATH', '')


def stop_forklift_monitor():
    active = getattr(builtins, '_warehouse_forklift_monitor', None)
    if active:
        active.close()
        builtins._warehouse_forklift_monitor = None


class Monitor:
    def __init__(self):
        self.timeline = omni.timeline.get_timeline_interface()
        if not self.timeline.is_playing():
            raise RuntimeError('Press Play first; monitor needs live PhysX tensors')
        self.stage = omni.usd.get_context().get_stage()
        roots = [p.GetPath() for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if ARTICULATION_PATH:
            roots = [p for p in roots if str(p) == ARTICULATION_PATH]
        self.sim_view = tensors.create_simulation_view('numpy')
        self.sim_view.set_subspace_roots('/')
        matches = []
        names = ['wheel_left_joint', 'wheel_right_joint', 'forklift_mast_slide_joint', 'forklift_fork_slide_joint']
        for p in roots:
            try:
                v = self.sim_view.create_articulation_view(str(p))
                dofs = list(v.shared_metatype.dof_names)
                if v.count == 1 and all(n in dofs for n in names):
                    matches.append((p, v, [dofs.index(n) for n in names]))
            except Exception:
                continue
        if len(matches) != 1:
            raise RuntimeError(f'Expected one forklift articulation; roots={roots}, matching={len(matches)}')
        self.path, self.view, self.ids = matches[0]
        self.stage_id = None
        if WAKE:
            sid = UsdUtils.StageCache.Get().GetId(self.stage)
            if not sid.IsValid():
                raise RuntimeError('Cannot identify live stage in USD cache; run read-only monitor instead')
            self.stage_id = sid.ToLongInt()
            self.robot_key = PhysicsSchemaTools.sdfPathToInt(self.path)
            self.physx = get_physx_simulation_interface()
        folder = Path.home()/'forklift_diagnostics'
        folder.mkdir(exist_ok=True)
        self.path_csv = folder / ('physics_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv')
        self.file = self.path_csv.open('w', newline='', buffering=1)
        self.writer = csv.writer(self.file)
        self.writer.writerow(['wall_s','sim_s','left_target_rad_s','right_target_rad_s','left_actual_rad_s','right_actual_rad_s','lift_target_mm','lift_actual_mm','root_x_m','root_y_m','root_z_m','pitch_deg','left_projected_effort','right_projected_effort','wake_sent'])
        self.last_wall = -math.inf
        self.last_sim = None
        self.stall_since = None
        self.last_wake = -math.inf
        self.sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(self.update, name='warehouse_forklift_monitor')
        print(f'Forklift PhysX monitor: {self.path}; CSV={self.path_csv}; wake={WAKE}')

    def close(self):
        self.sub = None
        if not self.file.closed:
            self.file.close()
            print(f'Monitor saved: {self.path_csv}')

    def update(self, _event):
        if not self.timeline.is_playing() or omni.usd.get_context().get_stage() != self.stage:
            self.close()
            return
        wall, sim = time.monotonic(), self.timeline.get_current_time()
        if wall-self.last_wall < 0.15:
            return
        self.last_wall = wall
        if self.last_sim is not None and sim < self.last_sim:
            self.close()
            return
        self.last_sim = sim
        try:
            l, r, m, f = self.ids
            q = self.view.get_dof_positions()[0]
            v = self.view.get_dof_velocities()[0]
            vt = self.view.get_dof_velocity_targets()[0]
            pt = self.view.get_dof_position_targets()[0]
            root = self.view.get_root_transforms()[0]
            x,y,z,w = map(float,root[3:7])
            pitch = math.degrees(math.asin(max(-1.0,min(1.0,2*(w*y-z*x)))))
            try:
                effort = self.view.get_dof_projected_joint_forces()[0]
                el, er = float(effort[l]),float(effort[r])
            except (AttributeError, RuntimeError):
                el=er=float('nan')
            stall = max(abs(vt[l]),abs(vt[r])) > 0.4 and max(abs(v[l]),abs(v[r])) < 0.05
            if stall:
                if self.stall_since is None:
                    self.stall_since = sim
            else:
                self.stall_since = None
            wake = False
            if WAKE and stall and sim-self.stall_since >= 0.5 and sim-self.last_wake >= 0.5:
                self.physx.wake_up(self.stage_id,self.robot_key)
                self.last_wake=sim
                wake=True
            self.writer.writerow([wall,sim,vt[l],vt[r],v[l],v[r],1000*(pt[m]+pt[f]),1000*(q[m]+q[f]),*root[:3],pitch,el,er,int(wake)])
        except Exception as exc:
            print('Monitor stopped:', repr(exc))
            self.close()


stop_forklift_monitor()
builtins._warehouse_forklift_monitor = Monitor()
builtins.stop_forklift_monitor = stop_forklift_monitor
