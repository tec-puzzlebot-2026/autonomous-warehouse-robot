# Warehouse forklift integration — measured bench follow-up

## Evidence and scope

Reviewed the supplied `SimForklift_Real.zip` and compared Git blob hashes with the
warehouse repository's `main` branch. The following already match exactly:

| Teammate ZIP | Existing repository | Git blob SHA-1 |
|---|---|---|
| `assets/robot_measured.usdc` | `simulation/assets/forklift/puzzlebot_forklift.usdc` | `09b43054864a98c718d394e8748e2312061b1bbc` |
| `assets/cargo_e80.usdc` | `simulation/assets/forklift/cargo.usdc` | `3db7fac0f3ea2d5b9efff36b2fee2d08236f6da5` |
| `scripts/physics.py` | `simulation/forklift_bench/scripts/physics.py` | `402d2668984211dcbbd0ea3cb1abd79243595a54` |

Paths in the table are relative to `main_ros/main_ros/`. The bench is already in
`simulation/forklift_bench`. Do not import the same assets a second time or replace
the warehouse with the one-box bench. The teammate's measured bench uses
namespaced topics, its own odometry convention, direct PhysX tensor controls,
and a virtual Tang Nano. The warehouse uses the existing ROS/OmniGraph interface,
axle-centered `base_link` and the current `forklift_bridge`. Copying the teammate's
pick JSON unchanged would introduce a 52 mm longitudinal reference-frame error.
The measured bench's claimed first-shelf result (28.74 mm lift, 195.18 mm box
movement) is a CPU aligned test, not a full autonomous warehouse validation.

## Changes included

- `main_ros/config/program_manager.yaml`: start `sim_forklift` in the core stage,
  before mapping. Command 12 mm startup clearance, as in the teammate's bench;
  wait for `/forklift/ready` before starting the rest of bring-up. The real robot
  and all other steps are unchanged. The real robot is still using its own lift.
- `main_ros/main_ros/manipulation/sim_forklift.py`: startup clearance, measured
  arrival confirmation and logging, suppress stale height/state reports, allow a
  fresh recovery interval if a previously reached goal is disturbed. Keep all
  previous command/state/stop topics. Optional startup disabled by default for
  independent users of the node.
- `main_ros/config/forklift/pick_sim.json`: synchronize both tolerances at 0.25 mm;
  retain current 4.5 mm fork clearance (25.1 mm first-shelf setpoint) and all other
  warehouse geometry/settings. Change clearance only after measuring the tip/shelf
  geometry. The benchmark's 3 mm is not silently substituted.
- `main_ros/test/test_sim_forklift_startup.py`: model unit tests.
- `simulation/scripts/prepare_forklift_stage.py`: audit existing warehouse against
  measured robot asset; explicitly apply bench scene and floor settings to a copy.
  Restore mismatched static robot physics attributes and material relationships
  only when compatible prims and schemas are present. Does not recreate graphs,
  replace geometry, change transforms, or remove collision geometry.
- `simulation/scripts/monitor_forklift_stage.py`: optional read-only live PhysX
  CSV; a separate opt-in wake-on-stall experiment reproduces the bench's explicit
  wake behavior without increasing motor targets or changing ROS commands.

The 12 mm startup height is a preventative change: starting the lift only in
Stage 4 leaves its earlier motion unregulated by the ROS lift controller. This
may contribute to ground scraping, pitch, or contact-history differences, but is
not a proven explanation for all previous stalls. The startup hold does not alter
set-down height or add a post-delivery retraction sequence. A full Isaac Sim test
is still required. The current controller retains its existing RGB-only pickup
and no-load-sensor behavior; virtual firmware is not substituted into the
warehouse, and no success is asserted based solely on lift movement.

## 1. Laptop: extract, test, commit

From the repository root (`git status` must be checked before extraction; preserve
any local edits first):

```bash
git status --short
git pull --ff-only origin main
unzip -l ~/Downloads/forklift_warehouse_integration.zip
unzip -o ~/Downloads/forklift_warehouse_integration.zip -d .
git diff -- main_ros/config/program_manager.yaml main_ros/config/forklift/pick_sim.json main_ros/main_ros/manipulation/sim_forklift.py
(cd main_ros && python3 -m pytest -q test/test_sim_forklift.py test/test_sim_forklift_startup.py)
git status --short
git add main_ros/config/program_manager.yaml main_ros/config/forklift/pick_sim.json \
  main_ros/main_ros/manipulation/sim_forklift.py \
  main_ros/test/test_sim_forklift_startup.py \
  main_ros/main_ros/simulation/scripts/prepare_forklift_stage.py \
  main_ros/main_ros/simulation/scripts/monitor_forklift_stage.py \
  main_ros/main_ros/simulation/FORKLIFT_WAREHOUSE_INTEGRATION.md
git diff --cached --stat
git commit -m "Integrate measured forklift bench startup and warehouse physics diagnostics"
git push origin main
```

The YAML baseline blob was `0f7bab59fea4b62be5ea95cbed3e1bc977bb7980` and the lift
controller baseline blob was `8e03896723aeafc0cd3093a01c80623c6a810a13` at review.
Review differences if newer commits appeared before extracting. The ZIP contains
full replacement files, not a patch. Do not stage any local world or credentials.

## 2. Spark host: pull

```bash
cd ~/data/ray_ws/ros2_ws/src/autonomous-warehouse-robot
git status --short
git pull --ff-only origin main
grep -n 'startup_height_mm' main_ros/config/program_manager.yaml
grep -n 'lift_tolerance_mm' main_ros/config/forklift/pick_sim.json
```

## 3. Spark container: build

Stop the previous mission and enter the existing ROS 2 Jazzy container.

```bash
cd /ws
source install/setup.bash
colcon build --symlink-install --packages-select main_ros
source install/setup.bash
CONFIG="$(ros2 pkg prefix --share main_ros)/config"
grep -n 'startup_height_mm' "$CONFIG/program_manager.yaml"
grep -n 'lift_tolerance_mm' "$CONFIG/forklift/pick_sim.json"
```

## 4. Isaac GUI: audit, then apply measured bench physics if appropriate

Stop the timeline and make a **Save As** copy of your existing warehouse USD in
the **same folder**, e.g. `final_forklift_test.usd`, so relative assets remain
resolvable. Use that copy, not the original. If its references are broken, restore
before proceeding. In Window > Script Editor execute:

```python
import runpy
from pathlib import Path
scripts = Path.home() / 'data/ray_ws/ros2_ws/src/autonomous-warehouse-robot/main_ros/main_ros/simulation/scripts'
runpy.run_path(str(scripts/'prepare_forklift_stage.py'), init_globals={'APPLY': False})
```

Review the identified robot, actual robot physics differences, graph nodes, and
floor collider candidates. If it cannot identify the robot or scene, do not force
it. Select the actual static ground collider in Stage and copy its prim path.
Then run (replace the example path with the actual collider path):

```python
runpy.run_path(str(scripts/'prepare_forklift_stage.py'), init_globals={
    'APPLY': True, 'FLOOR_PATH': '/World/Floor'})
```

If multiple robots exist, pass `ROBOT_PATH` explicitly. The script restores
compatible differences against the measured asset and uses the teammate's CPU
PhysX, MBP broadphase, 120 Hz, floor static/dynamic friction 0.85/0.65 and floor
contact/rest offsets 0.0006/0 m. No global offset change is made to other objects.
If incompatible prims or stronger session opinions exist, do not assume success;
inspect the printed report. Review and save the copy with Ctrl+S. Changing CPU/GPU
physics or 120 Hz may affect performance in the full warehouse. RTX rendering is
not disabled. If this is too slow, test the startup change on the original stage
separately before applying the bench settings. Keep only one warehouse playing.

## 5. Run a controlled comparison

Play Isaac from reset. In the Spark container:

```bash
cd /ws && source install/setup.bash
ros2 launch main_ros main.launch.py mode:=sim
```

Press S for bring-up. The lift is now part of core, and should reach 12 mm before
mapping begins. Verify from a second container terminal:

```bash
ros2 param get /sim_forklift startup_height_mm
ros2 param get /sim_forklift tolerance_mm
ros2 topic echo /forklift/ready --once
ros2 topic echo /forklift/current_height_mm --once
```

Expected: startup 12.0, tolerance 0.25, ready true, measured 11.75–12.25 mm before
first pickup (not a guaranteed physical fork-tip clearance). Look for ARRIVED and
measured/error lines in sim_forklift.txt. The new startup gate intentionally blocks
bring-up if joint feedback is missing or lift cannot achieve the tolerance.

In a second terminal, record the command path and feedback before Stage 4:

```bash
mkdir -p /ws/maps/diagnostics
ros2 bag record -o "/ws/maps/diagnostics/forklift_$(date +%Y%m%d_%H%M%S)" \
  /clock /cmd_vel /cmd_vel_in /joint_states /wheel/odom \
  /forklift/target_height_mm /forklift/current_height_mm /forklift/state \
  /forklift/joint_command /mission/state /restock/status
```

Ctrl+C the bag recorder after the run. On the Isaac host, optionally start the
read-only monitor while the timeline is playing:

```python
runpy.run_path(str(scripts/'monitor_forklift_stage.py'))
```

CSV location: `~/forklift_diagnostics/physics_*.csv`. The monitor captures actual
wheel velocity targets and wheel movement, summed prismatic height, root pose and
pitch, and projected joint efforts if available. Stop via `stop_forklift_monitor()`
in Script Editor or stop/pause the timeline. The API needs a live initialized
PhysX articulation, and the exact GUI runtime was not available for testing here.
If the monitor cannot initialize, use the ROS bag instead.

For the same physical box and map, compare a full mission and restock-only. Do not
use `map:=restock` for controlled comparisons: it can select a different map.
If the bag shows nonzero `/cmd_vel` but the PhysX wheel targets are zero, inspect
the OmniGraph subscriber/controller; if targets are nonzero and both wheels are
stationary, investigate motor effort, contacts, articulation sleep, or friction.
If wheels turn but the robot root does not move, inspect traction and contact.
If actual fork height is wrong, inspect the lift target/feedback and base pitch.

Only after collecting a read-only baseline, test the optional wake assist:

```python
runpy.run_path(str(scripts/'monitor_forklift_stage.py'), init_globals={'WAKE_ON_STALL': True})
```

This is an A/B experiment; it does not change velocities, disable collisions, or
force the robot through obstacles. If wake alone fixes it, investigate how the
warehouse graph wakes the articulation, versus the bench's wake-on-command path.
Do not treat wake assist as a production fix without repeated testing.

## Validation boundary

Python files were syntax checked; configuration parsed and confirmed unchanged
for real mode; model tests were executed in a non-ROS environment. The actual
warehouse `final.usd`, GPU/CPU physics runtime and ROS integration were not
available to execute here. Save a separate USD copy, and compare logs before
claiming the full mission is fixed. The existing independent forklift bench can
still be run as a regression check according to its own README on a separate ROS
domain, with the main warehouse stopped.
