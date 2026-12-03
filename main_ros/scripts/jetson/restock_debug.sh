#!/usr/bin/env bash
# restock_debug.sh — real robot: start at stage 4 (restocking) from a saved mission.
#
# Stage 1 (mapping) and stage 2 (map tour) are skipped: Planisferio loads the saved
# map, the robot's pose is sent as the map origin (where mapping began), stage 3 plans
# the route and stage 4 starts by itself. Put the robot where it stood when mapping
# started, facing the same way, then run (on the Jetson):
#
#   restock_debug.sh                      # newest mission folder with a drop zone
#   restock_debug.sh 20261203_200708      # that mission folder
#   restock_debug.sh latest               # the newest mission folder
#   restock_debug.sh restock walnut       # delivery only: as if a walnut box were on the forks
#
# Extra launch arguments go after "--":  restock_debug.sh restock "" -- autostart:=false
# The monitor and Foxglove: host.launch.py on the laptop, as for a full run.
# Author: Raymundo Gomez
set -eo pipefail

MAP="${1:-restock}"
DELIVER="${2:-}"
shift $(( $# > 2 ? 2 : $# )) || true
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")

source /opt/ros/humble/setup.bash
source "$HOME/te3003b_ws/install/setup.bash"

MISSIONS="$HOME/maps/missions"
case "$MAP" in
  restock)
    FOLDER=""
    for d in $(ls -1d "$MISSIONS"/*/ 2>/dev/null | sort -r); do
      if grep -q "drop_zone" "$d/zones.yaml" 2>/dev/null; then FOLDER="${d%/}"; break; fi
    done ;;
  latest) FOLDER="$(ls -1d "$MISSIONS"/*/ 2>/dev/null | sort | tail -n 1)"; FOLDER="${FOLDER%/}" ;;
  /*)     FOLDER="$MAP" ;;
  *)      FOLDER="$MISSIONS/$MAP" ;;
esac
if [ -z "$FOLDER" ] || [ ! -d "$FOLDER" ]; then
  echo "No mission folder for '$MAP' in $MISSIONS:"; ls -1 "$MISSIONS" 2>/dev/null | tail -n 5
  exit 1
fi

echo "Mission folder: $FOLDER"
for f in landmarks.yaml zones.yaml logos.yaml docks.yaml; do
  [ -f "$FOLDER/$f" ] && { echo "--- $f"; grep -E "id:|label:|company:" "$FOLDER/$f" | head -n 12; }
done
if ! grep -q "company:" "$FOLDER/docks.yaml" 2>/dev/null; then
  echo "NOTE: no docks in this folder (no logo was placed in stage 2): every box goes to"
  echo "      the drop zone. Run stage 2 until it sees the logos to sort by company."
fi
echo "Robot at the mapping start pose? Starting in 3 s (Ctrl+C to stop)..."
sleep 3

ARGS=(mode:=real "map:=$FOLDER" start_pose:=origin restock_only:=true autostart:=true)
[ -n "$DELIVER" ] && ARGS+=("deliver_only:=$DELIVER")
exec ros2 launch main_ros main.launch.py "${ARGS[@]}" "${EXTRA[@]}"
