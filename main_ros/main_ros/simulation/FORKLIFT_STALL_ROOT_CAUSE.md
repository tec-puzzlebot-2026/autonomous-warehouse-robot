# Forklift insertion stall: full mission versus `restock_only`

Investigation of the December 5 runs (`program_manager_sim_2026-12-05_18-26-09`, picked
two boxes; `program_manager_sim_2026-12-05_18-52-28`, aborted after six pushes) against
the repository at `b6fa3f2`. Findings are marked **confirmed** (shown by the source, the
assets or the logs) or **hypothesis** (consistent with the evidence, not yet measured).

## 1. Summary

The stall is not caused by the execution mode. It is a geometric misfit between the
simulated fork tines and the pallet pocket, which some boxes tolerate and others do not.
The two launch modes always reach different boxes first, which makes the fault look
mode-dependent.

* **Confirmed.** In the failed run, the base stopped with the fork tips at the box face:
  3 mm past the face that pick_back measured, or 4 mm short of the face that restocking
  measured. Six pushes at 0.12 m/s, with alternating turns, produced no linear or
  angular motion at all. That is rigid contact at the front of the pallet, not a
  starved or slipping drive.
* **Confirmed.** `pick_sim.json` describes 6 mm tines with a -0.6 mm tip offset, which
  are the real robot's numbers. The simulated tine colliders are 10 mm thick, and their
  underside sits at exactly the reported lift height. At the 4.5 mm clearance setting
  (insertion at 25.1 mm), the tines clear the pallet crossbars by only 1.9 mm. PhysX
  begins generating contacts 1.2 mm apart (two 0.6 mm contact offsets), and a nose-up
  pitch of 0.6° raises the tips 1.9 mm. Changing the box, its resting height, or the
  approach can therefore decide whether a pick succeeds.
* **Confirmed.** The lateral gate (`max_lateral_error_m` 0.018) admits offsets that put
  a tine into the center runner. The tines have only 15 mm of room on that side.
* **Confirmed.** The clearance was retuned seven times on December 4 and 5
  (3 → 3.5 → 3 → 4.5 → 6.5 → 6 → 5 → 4.5). The real robot and the teammate's measured
  bench both insert at 23.6 mm (clearance 3). That value centers the 10 mm tines in the
  pocket, with 3.6 mm below and 3.4 mm above.
* **Confirmed.** Nothing in the Program Manager, restocking, Sendero or the forklift
  bridge publishes velocity while a PickBox runs, in either mode.
* **Hypothesis, strongly supported.** Each mode keeps failing or succeeding because the
  first box is chosen deterministically from the start pose.
  * `restock_only` starts at the spawn point, takes the viewpoint at (0.23, 0.03), and
    finds the box at about (1.24, 0.26), approached facing +y.
  * The full mission starts Stage 4 wherever the Stage-2 tour stopped, here (0.68, 0.90).
    It takes the viewpoint at (0.83, 0.98) and finds the box at about (2.6, 1.43),
    approached facing +x.
  * The failing box has never been tried with `restock_only`.

Fix (simulation only): `pick_sim.json` now states the simulated 10 mm tines, inserts at
23.6 mm (`fork_clearance_mm` 3.0), and narrows `max_lateral_error_m` to 0.012. A test
ties these values to the measured assets. Stall messages now say where the tips stand
relative to the face, and a new Isaac probe measures the pocket clearances and contacts
live.

## 2. The evidence from the logs

| | 18:26 `restock_only` (box at ~1.24, 0.26) | 18:52 full mission (box at ~2.6, 1.43) |
|---|---|---|
| Stage-4 start | spawn, loaded session, `start_pose` origin | end of Stage-2 tour (map 0.68, 0.90) |
| First patrol viewpoint | (0.225, 0.025) | (0.825, 0.975) |
| Approach heading | +y (yaw 1.571) | about +x (yaw 0.6 → square to the rack) |
| Restock final docking | -0.1 cm, -1.1° | +0.2 cm, +2.3° |
| pick_back RGB face / lateral | 0.289 m / +7 mm | 0.296 m / -3 mm |
| Insertion travel planned | 0.194 m | 0.201 m |
| Result | depth reached (19 s), lifted, delivered | stopped with 82 mm to go |
| Tip position at the stall | n/a | 0.1799 + 0.1191 = 0.299 m, face 0.296 m |
| Base response to 6 pushes | n/a | 0 m/s, 0 rad/s (odometry and SLAM) |

During insertion, wheel odometry moved from (1.574, 1.121) to (1.599, 1.235) at
0.046–0.071 m/s, matching the 0.06–0.065 m/s commands, and then stopped dead. A drive
fault would stall at an arbitrary point. This stall occurred exactly where the tips meet
the pallet.

## 3. The two execution paths

| Step | Full mission | `restock_only:=true` | Affects the pick? |
|---|---|---|---|
| Planisferio | live mapping, then `localization only` at Stage 4 | loads `planisferio_session.npz`, `start_pose`, localization only | Only which box and approach. pick_back runs on `/wheel/odom` relative to its own origin. |
| Frontera | runs Stage 1, STOP, SIGINT at Stage 2 | never started | No. Gone before Stage 4. |
| Stage 2 | aruco_detector, logo_detector, vision_overlay, landmark_mapper; map tour through Sendero goals | skipped | No. The tour only sends Sendero goals; aruco and landmark nodes are stopped before Stage 4. |
| logo_detector, vision_overlay | started in Stage 2, kept | started in Stage 4 | No. Camera consumers only. |
| Mission folder | the one just saved (`20261205_185856`) | newest with a drop zone (`20261205_001315`) | Docks and route only. |
| Stage 4 bring-up | box_far, box_target, qr_reader, sim_forklift, forklift | same | Identical commands. |
| PickBox | `forklift_pick_back --config pick_sim.json --level first --execute` | same | Identical. |

Who can move the base during PICK:

* **Program Manager.** `zero_velocity()` is called only from `_halt`, stop, shutdown
  and Stage-4-done (`mission_core.py` 733, 836, 909; `program_manager.py` 830). None of
  these happen during a pick.
* **Restocking.** `_enter_PICK` only awaits `p.pick(...)`, and its `cmd_pub` stays idle
  until the result returns.
* **Sendero.** `_idle_output` publishes a few zero commands after a task ends and then
  nothing (`navigator.py` 598). Its last task was cancelled 93 s before the insertion.
* **forklift_bridge.** It is the only relay from `/cmd_vel_in` to `/cmd_vel`.
  pick_back aborts if `/cmd_vel_in` gains a second publisher.

## 4. Findings, ranked

1. **Confirmed (root cause of the stall): the tine height in the sim config is computed
   for the wrong tines.**
   * The tine colliders (`forklift_fork_carriage_link/collisions/mesh_1`, `mesh_2`) span
     x 0.1319–0.2319 and |y| 0.020–0.030, and are 10 mm thick, with their underside at
     z = lift height.
   * The pallet (`cargo.usdc`) has runners 17 mm high, with the crossbars' underside at
     17 mm and the first crossbar beginning 5 mm behind the face.
   * At 25.1 mm the tines span 25.1–35.1 mm, leaving 5.1 mm below and 1.9 mm above when
     the pallet rests on the 20 mm shelf.
   * At 23.6 mm the tines span 23.6–33.6 mm, leaving 3.6 mm below and 3.4 mm above.
   * The `/forklift/current_height_mm` value of 25.100 is the sum of both slide joints.
     It says nothing about pitch or about where the pallet sits.
2. **Confirmed: the lateral gate is wider than the pocket allows.** Between each tine and
   the center runner there are 15 mm; to the outer runners there are 20 mm. The 18 mm gate
   therefore accepts a guaranteed collision. In the failed run, the restocking estimate
   (+0.2 cm) and the RGB estimate (-3 mm) agreed to within 5 mm, which suggests the
   vertical cause dominated there. On December 4, differences of 10–11 mm were recorded.
3. **Hypothesis: box-specific vertical offset.** The tight 1.9 mm top clearance absorbs
   any of the following:
   * a pallet resting a millimeter low or tilted,
   * a rack whose shelf top is not exactly 20 mm,
   * a 0.6° nose-up pitch, for example from the +2.3° approach and the steering
     correction.

   The probe measures these directly.
4. **Ruled out by the code: competing velocity commands, stale navigation goals, Frontera,
   the map tour, and timers or subscriptions left from earlier stages.**
5. **Ruled out as the stall mechanism: map orientation, odometry drift and localization
   corrections.** These change which box is approached and from where. The insertion
   itself runs on odometry relative to its own origin, over 0.2 m.
6. **Not verifiable from the repository: OmniGraph controllers, articulation sleep, and
   long-run PhysX state.** The graphs live in the warehouse stage, which is not versioned.
   The stall pattern argues against them, since the base drove normally and then stopped
   at a geometric boundary. Use `monitor_forklift_stage.py` and the bag below to confirm.

## 5. Controlled experiments

Run all of them with Isaac reset before each run, and with `probe_fork_pocket.py`,
`monitor_forklift_stage.py` and the bag recording.

* **E1. Same box, both modes (isolates mode from box).**
  1. Note the Stage-4 start pose of a failing full mission (here map 0.68, 0.90,
     yaw 0.09 rad).
  2. Reset Isaac and, with the timeline stopped, move the robot's root prim to that pose.
     The map origin is the spawn pose, so world pose = spawn pose composed with the map
     pose.
  3. Run `restock_only` with `map:=/ws/maps/missions/20261205_185856
     start_pose:=0.68,0.90,0.09`.

  If the old config also fails here, mode is excluded.
* **E2. Height on the failing box.** Run E1 with `fork_clearance_mm` 4.5, then with 3.0.
  Compare `top_room_mm` and the `contacts` column at the stall.
* **E3. Known-good box in the full mission.** In a stage copy, swap the failing box with
  the 18:26 box. If the full mission then picks first time, the fault follows the box.
* **E4. Regression.** Run the full mission with the new config across 5 boxes. Every
  insertion should show `top_room_mm` and `lateral_mm` of at least 2 mm, and no
  `patin` or `travesano` in `contacts` before the depth is reached.

## 6. Instrumentation

* **`simulation/scripts/probe_fork_pocket.py` (new).** Records, for the nearest pallet,
  the tine depth past the face, the room under the crossbars, the room above the pallet
  bottom and the room beside the runners. It also records root pitch and roll, the lift
  height, and every collider the fork carriage touches, with impulse (PhysX contact
  reports, session layer only).
* **`simulation/scripts/monitor_forklift_stage.py` (existing).** Records PhysX wheel
  velocity targets against the actual wheel velocities, projected efforts, and pitch.
* **ROS bag:** `/clock /cmd_vel /cmd_vel_in /joint_states /wheel/odom
  /forklift/target_height_mm /forklift/current_height_mm /forklift/state
  /pick_back_real/status /mission/state /restock/status`.
* **pick_back stall messages** now carry the tip position relative to the face, the lift
  height and the RGB lateral offset (for example `puntas +3 mm de la cara, elevador
  25.1 mm, lateral RGB -3 mm`). From the log alone, a pallet contact can then be told
  apart from a traction stall.

## 7. The fix

* **`config/forklift/pick_sim.json`.**
  * `fork_thickness_mm` 6 → 10 (the simulated collider).
  * `fork_clearance_mm` 4.5 → 3.0, which inserts at 23.6 mm, the bench and real-robot
    value, centered in the pocket.
  * `max_lateral_error_m` 0.018 → 0.012, leaving 3 mm to the center runner.
  * `fork_tip_height_at_zero_mm` stays -0.6, because a test requires the real and sim
    files to share the CAD numbers. With it, the 23.6 mm goal leaves 3.6 mm below and
    3.4 mm above.
* **`test/test_pick_sim_geometry.py`.** Fails if the sim pick geometry leaves less than
  3 mm on any side of the measured tines. It fails on the old file.
* **`pick_back.py`.** Diagnostic text only; the control behavior is unchanged.
  `pick_real.json` is untouched.

A pick that still stalls after this change will report where the tips stood. If they
stood at the face, read the probe's `contacts` column for that box.
