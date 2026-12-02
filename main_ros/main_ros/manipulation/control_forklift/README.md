# control_forklift — forklift control (Tang Nano 9K lift + IR sensors)

The real robot runs the validated `control_forklift` package from
`/home/puzzlebot/forklift_ws`. The copy inside `main_ros` remains available for
the forklift bench simulation; the real Program Manager sources
`~/forklift_ws/install/setup.bash` and runs `control_forklift controlador` and
`control_forklift operar` from that package.

| Command | What it does |
|---|---|
| `ros2 run control_forklift controlador` | real Tang serial owner in `forklift_ws` (start first; the Program Manager starts it automatically) |
| `ros2 run control_forklift operar` | real lift interface; homes on D3 or D5 at startup and confirms physical zero for 0 mm goals |
| `ros2 run main_ros forklift_controller` / `forklift_operate` | older bundled copy for the forklift bench; not selected by real Program Manager |
| `ros2 run main_ros forklift_pick_back --config <pick.json> --level floor\|first --execute --wait-for-ready` | supervised pick: on `"Ready Pick Up"` (std_msgs/String on `pick_back_real/command`) it confirms the box (camera + IR), aligns, inserts the forks, lifts, backs out; answers `Done` or `Error: <reason>` on `pick_back_real/result` |
| `ros2 run control_forklift calibrar` | real lift calibration when the physical geometry changes; normal startup reuses the measured map |

Files: `terminal.py` (lift calibration), `controller.py` (serial owner), `client.py` (its local socket client),
`link.py` + `protocol.py` (Tang UART frames), `calibration.py` (lift travel and
checkpoint), `operate.py` (ROS node), `pick_back.py` + `pick_geometry.py` (the pick).

The Program Manager calls the forklift through `PickBox` / `SetDownBox`
(`warehouse_msgs`). `forklift_bridge` runs the pick routine and sends a 0 mm
target for deposit. On the real robot, `operar` homes against D3 or D5 at startup
and announces `READY_STOPPED` only after the physical switch updates B. The
Program Manager waits for that exact state before starting `forklift_bridge`.
After a deposit, `operar` announces `ARRIVED` only after D3 or D5 confirms the
physical zero; cancel or timeout requests `forklift/stop`.

The Jetson needs the working `control_forklift` package and its measured
`~/forklift_ws/calibracion_elevador.json`. Edit `forklift_overlay`,
`forklift_port`, and `forklift_calibration` in `config/program_manager.yaml` if
their paths differ. Build and source both workspaces before launching the real
mission. Check that the FPGA has the zero-by-switch firmware and that D3/D5
telemetry is present; a height message alone does not establish a physical zero.

The real pick config is `config/forklift/pick_real.json`. Its height limit is
110 mm, matching the current effective calibrated travel. The corresponding
sim config retains the simulation lift's 246 mm travel. The current pick routine
supports the floor and the 20 mm shelf; level 2 returns an explicit failure.

## Firmware and the real robot's pick config

`firmware/nano/IR01.ino` and `firmware/rtl/` are the original imported sources.
The real Tang must use the newer tested zero-by-switch bitstream from the
ControlForklift project. `config/forklift/pick_real.json` contains the current
pick geometry; verify the measurements against the assembled robot before
autonomous picks.

## Deposit (SetDownBox)

From the teammate's physics test (pick, carry, deposit, all passing in Isaac): the
forks go down to the bottom, the box is left to settle, then the robot backs away
slowly and the forks slide out from under the pallet. `forklift_bridge` does the
first two (`set_down_height_mm` 0, `set_down_settle_s` 1.0); restocking backs out.
