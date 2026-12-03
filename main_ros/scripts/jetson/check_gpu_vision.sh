#!/usr/bin/env bash
# Everything the GPU detectors need on the Jetson, one line each (read-only, safe to run
# any time):  main_ros/scripts/jetson/check_gpu_vision.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${MODELS_DIR:-$HERE/../../main_ros/vision/models}"
ok()   { printf '  [ok]   %s\n' "$*"; }
bad()  { printf '  [FAIL] %s\n' "$*"; }
py()   { python3 -c "$1" 2>&1 | tail -n 1; }

echo "System"
printf '  %s\n' "$(head -n 1 /etc/nv_tegra_release 2>/dev/null || echo 'no /etc/nv_tegra_release')"
printf '  power mode: %s\n' "$(sudo -n nvpmodel -q 2>/dev/null | head -n 1 || echo '(run with sudo to see)')"
printf '  default target: %s\n' "$(systemctl get-default)"
echo "Python $(python3 -c 'import sys; print(sys.version.split()[0])')"
r=$(py "import numpy; print(numpy.__version__)") && \
    python3 -c "import numpy, sys; v = tuple(int(x) for x in numpy.__version__.split('.')[:2]); sys.exit(v >= (1, 24))" \
    && ok "numpy $r" || bad "numpy $r (scipy here needs numpy<1.24: pip3 install --user 'numpy<1.24')"
python3 -c "import scipy.sparse" 2>/dev/null && ok "scipy.sparse imports" || bad "scipy.sparse: $(py 'import scipy.sparse')"
python3 -c "import tensorrt" 2>/dev/null && ok "tensorrt $(py 'import tensorrt; print(tensorrt.__version__)')" \
    || bad "tensorrt not importable -> main_ros/scripts/jetson/install_tensorrt_python.sh"
python3 -c "import ctypes, ctypes.util; ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so')" 2>/dev/null \
    && ok "CUDA runtime (libcudart) loads" || bad "libcudart not found by the dynamic loader (ldconfig -p | grep cudart)"
echo "Models in $MODELS"
for m in logos_yolo11n boxes_seg_v1 boxes_seg_v2; do
    [ -f "$MODELS/$m.engine" ] && ok "$m.engine" || bad "$m.engine missing -> main_ros/scripts/jetson/build_engines.sh"
done
CONFIG="$HERE/../../config"
[ -f "$CONFIG/near_box.yaml" ] && ok "config/near_box.yaml (box_target ROI and thresholds)" \
    || bad "config/near_box.yaml missing (git pull?): box_target will not start"
for m in logos_yolo11n boxes_seg_v1 boxes_seg_v2; do
    if [ -f "$MODELS/$m.engine" ] && [ "$MODELS/$m.onnx" -nt "$MODELS/$m.engine" ]; then
        bad "$m.engine is older than $m.onnx -> rebuild: main_ros/scripts/jetson/build_engines.sh $m.onnx"
    fi
done
echo "Camera"
command -v gst-launch-1.0 >/dev/null && ok "GStreamer tools" || bad "gst-launch-1.0 missing"
pkg-config --exists gstreamer-app-1.0 gstreamer-video-1.0 && ok "GStreamer dev files (C++ camera)" \
    || bad "GStreamer dev files missing: sudo apt install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev"
{ [ -f /usr/include/turbojpeg.h ] || pkg-config --exists libturbojpeg; } && ok "libturbojpeg (compressed images)" \
    || bad "libturbojpeg missing: sudo apt install libturbojpeg0-dev (else no /camera/image_rect/compressed)"
