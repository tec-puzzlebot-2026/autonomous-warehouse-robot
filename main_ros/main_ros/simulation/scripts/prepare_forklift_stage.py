"""Audit/apply the measured forklift bench's physics to an existing warehouse.

Run in the Isaac Sim Script Editor with the simulation STOPPED, on a saved
COPY of the warehouse in the same directory as its original. No ROS graphs,
transforms, geometry, camera, textures, or box labels are replaced.

runpy.run_path(path, init_globals={'APPLY': False})  # audit (default)
runpy.run_path(path, init_globals={'APPLY': True, 'FLOOR_PATH': '/World/Floor'})
The floor path must refer to the actual static floor collider, not a parent.
Changes are authored to the currently open root layer. Save manually after review.
"""
from pathlib import Path
import omni.timeline
import omni.usd
from pxr import PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

APPLY = globals().get('APPLY', False)
FLOOR_PATH = globals().get('FLOOR_PATH', '')
ROBOT_PATH = globals().get('ROBOT_PATH', '')
SOURCE = Path(__file__).resolve().parent.parent / 'assets/forklift/puzzlebot_forklift.usdc'


def descendants(root):
    return Usd.PrimRange(root, Usd.TraverseInstanceProxies())


def physics_attribute(attr):
    name = attr.GetName()
    return (name.startswith(('physics:', 'physx', 'drive:')) and
            not name.endswith((':targetPosition', ':targetVelocity')) and
            attr.HasAuthoredValueOpinion() and not attr.GetNumTimeSamples())


def equivalent(a, b):
    return a == b


def main():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError('Open your warehouse first')
    if omni.timeline.get_timeline_interface().is_playing():
        raise RuntimeError('Stop the timeline before auditing/applying physics')
    if not SOURCE.is_file():
        raise RuntimeError(f'Versioned robot asset not found: {SOURCE}')
    if abs(UsdGeom.GetStageMetersPerUnit(stage)-1.0) > 1e-8 or UsdGeom.GetStageUpAxis(stage) != 'Z':
        raise RuntimeError('Expected warehouse in meters, Z-up; no edits made')
    src_stage = Usd.Stage.Open(str(SOURCE))
    src = src_stage.GetDefaultPrim()
    if not src:
        raise RuntimeError('Source robot has no default prim')
    wheel = [p for p in descendants(src) if p.GetName() == 'wheel_left_joint' and p.IsA(UsdPhysics.Joint)]
    if len(wheel) != 1:
        raise RuntimeError('Cannot identify measured source wheel joint')
    rel = str(wheel[0].GetPath().MakeRelativePath(src.GetPath()))
    candidates = []
    for p in stage.Traverse(Usd.TraverseInstanceProxies()):
        path = str(p.GetPath())
        if p.IsA(UsdPhysics.Joint) and path.endswith('/'+rel):
            candidates.append(path[:-(len(rel)+1)])
    if ROBOT_PATH:
        candidates = [p for p in candidates if p == ROBOT_PATH]
    if len(candidates) != 1:
        raise RuntimeError(f'Expected one measured robot; candidates={candidates}. Set ROBOT_PATH explicitly.')
    robot = stage.GetPrimAtPath(candidates[0])
    print(f'Robot: {robot.GetPath()} | source: {SOURCE}')
    print('Robot prim stack:', [x.layer.identifier for x in robot.GetPrimStack()])
    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1:
        raise RuntimeError(f'Expected one PhysicsScene; found {[str(p.GetPath()) for p in scenes]}')
    scene = scenes[0]
    print('PhysicsScene:', scene.GetPath())
    scene_settings = {'physxScene:timeStepsPerSecond': (Sdf.ValueTypeNames.UInt, 120),
                      'physxScene:enableGPUDynamics': (Sdf.ValueTypeNames.Bool, False),
                      'physxScene:broadphaseType': (Sdf.ValueTypeNames.Token, 'MBP')}
    for name, (_, wanted) in scene_settings.items():
        a = scene.GetAttribute(name)
        print(f'  {name}: {a.Get() if a else None} -> {wanted}')
    floor_candidates = [str(p.GetPath()) for p in stage.Traverse(Usd.TraverseInstanceProxies())
                        if p.HasAPI(UsdPhysics.CollisionAPI) and not p.GetPath().HasPrefix(robot.GetPath())
                        and any(k in str(p.GetPath()).lower() for k in ('floor', 'ground'))]
    print('Floor collider candidates (verify the actual floor):', floor_candidates)
    floor = stage.GetPrimAtPath(FLOOR_PATH) if FLOOR_PATH else None
    if floor:
        print('Selected floor:', floor.GetPath(), 'bound physics material:',
              UsdShade.MaterialBindingAPI(floor).ComputeBoundMaterial('physics')[0])
        for name in ('physxCollision:contactOffset', 'physxCollision:restOffset'):
            a = floor.GetAttribute(name)
            print(' ', name, a.Get() if a else None)
    changes, bindings, missing = [], [], []
    for p in descendants(src):
        dest_path = p.GetPath().ReplacePrefix(src.GetPath(), robot.GetPath())
        dest = stage.GetPrimAtPath(dest_path)
        attrs = [a for a in p.GetAttributes() if physics_attribute(a)]
        binding = p.GetRelationship('material:binding:physics')
        targets = binding.GetTargets() if binding else []
        if not attrs and not targets:
            continue
        if not dest or dest.GetTypeName() != p.GetTypeName():
            missing.append(f'missing or different prim: {dest_path}')
            continue
        required = {s for s in p.GetAppliedSchemas() if s.startswith(('Physics', 'Physx'))}
        absent = required - set(dest.GetAppliedSchemas())
        if absent:
            missing.append(f'{dest_path}: missing schemas {sorted(absent)}')
        for attr in attrs:
            old = dest.GetAttribute(attr.GetName())
            value = attr.Get()
            if value is None:
                continue
            if not old or not equivalent(old.Get(), value):
                changes.append((dest, attr, value))
        if targets:
            if not all(t.HasPrefix(src.GetPath()) for t in targets):
                missing.append(f'{dest_path}: external physics material target')
                continue
            wanted = [t.ReplacePrefix(src.GetPath(), robot.GetPath()) for t in targets]
            if not all(stage.GetPrimAtPath(t) for t in wanted):
                missing.append(f'{dest_path}: missing physics material {wanted}')
                continue
            current = dest.GetRelationship('material:binding:physics')
            if not current or current.GetTargets() != wanted:
                bindings.append((dest, wanted))
    print(f'Robot static physics differences: {len(changes)} attrs, {len(bindings)} material bindings')
    for dest, attr, value in changes:
        old = dest.GetAttribute(attr.GetName())
        print(f'  {dest.GetPath()} {attr.GetName()}: {old.Get() if old else None} -> {value}')
    for dest, wanted in bindings:
        print(f'  {dest.GetPath()} physics material -> {wanted}')
    for msg in missing:
        print('  WARNING:', msg)
    print('Existing OmniGraph nodes (not modified):')
    for p in stage.Traverse():
        a = p.GetAttribute('node:type')
        if a and a.Get() and any(k in str(a.Get()).lower() for k in ('articulation', 'differential', 'jointstate', 'tick', 'physicsstep')):
            print(' ', p.GetPath(), a.Get())
    if not APPLY:
        print('AUDIT ONLY: no edits. Set APPLY=True and FLOOR_PATH to the correct collider to apply.')
        return
    if not floor or not floor.HasAPI(UsdPhysics.CollisionAPI) or floor.IsInstanceProxy():
        raise RuntimeError('Set FLOOR_PATH to an editable, actual static floor collider; no edits made')
    if floor.GetPath().HasPrefix(robot.GetPath()) or floor == robot:
        raise RuntimeError('Floor cannot be part of the robot')
    ancestor = floor
    while ancestor and not ancestor.IsPseudoRoot():
        if ancestor.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(ancestor).GetRigidBodyEnabledAttr().Get():
            raise RuntimeError('Selected floor is a rigid body; select the static floor collider instead')
        ancestor = ancestor.GetParent()
    if missing or any(p.IsInstanceProxy() for p, _, _ in changes) or any(p.IsInstanceProxy() for p, _ in bindings):
        raise RuntimeError('Robot geometry/schema/instance mismatch: inspect warnings; no edits made')
    layer = stage.GetRootLayer()
    if layer.anonymous or not layer.permissionToEdit:
        raise RuntimeError('Save an editable warehouse copy first')
    print('Applying to root layer:', layer.identifier)
    with Usd.EditContext(stage, layer):
        PhysxSchema.PhysxSceneAPI.Apply(scene)
        for name, (typ, wanted) in scene_settings.items():
            scene.CreateAttribute(name, typ).Set(wanted)
        for dest, attr, value in changes:
            dest.CreateAttribute(attr.GetName(), attr.GetTypeName(), attr.IsCustom(), attr.GetVariability()).Set(value)
        for dest, wanted in bindings:
            UsdShade.MaterialBindingAPI.Apply(dest)
            dest.CreateRelationship('material:binding:physics', custom=False).SetTargets(wanted)
        material = UsdShade.Material.Define(stage, '/ForkliftBenchFloorContact')
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(0.85)
        api.CreateDynamicFrictionAttr(0.65)
        api.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(floor).Bind(material, materialPurpose='physics')
        collision = PhysxSchema.PhysxCollisionAPI.Apply(floor)
        collision.CreateContactOffsetAttr(0.0006)
        collision.CreateRestOffsetAttr(0.0)
    # Stronger session-layer opinions can mask root-layer overrides.
    unresolved = [name for name, (_, wanted) in scene_settings.items() if scene.GetAttribute(name).Get() != wanted]
    unresolved += [f'{p.GetPath()}:{a.GetName()}' for p,a,v in changes if p.GetAttribute(a.GetName()).Get() != v]
    if unresolved:
        print('WARNING: stronger layer opinions remain:', unresolved)
    print('Done. Review changes, then Ctrl+S to save this COPY. RTX rendering remains enabled; CPU physics only.')


main()
