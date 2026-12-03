#!/usr/bin/env bash
# TensorRT for the Jetson's Python 3 (Ubuntu 20.04 = Python 3.8).
#
# JetPack 4.6 ships TensorRT 8.2 with Python bindings for Ubuntu 18.04's Python 3.6
# only; on a 20.04 image `import tensorrt` fails. The bindings are open source, so this
# builds them for the system python3 against the TensorRT libraries already installed
# (same release branch), and installs the wheel for this user without touching numpy.
#
#   main_ros/scripts/jetson/install_tensorrt_python.sh
#
# Takes 20-40 min on a Nano. Close the robot stack first (it needs the RAM).
# Environment: WORK_DIR (default ~/trt_py_build), JOBS (default 2),
#              FULL_SUBMODULES=1 if the build complains about missing ONNX headers.
set -euo pipefail

PY=python3
if "$PY" -c "import tensorrt" 2>/dev/null; then
    echo "tensorrt already importable: $("$PY" -c 'import tensorrt; print(tensorrt.__version__)')"
    exit 0
fi

PYVER=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
MINOR=${PYVER#*.}
TRT_VER=$(dpkg-query -W -f='${Version}' libnvinfer8 2>/dev/null | cut -d- -f1 || true)
if [ -z "$TRT_VER" ]; then
    echo "libnvinfer8 (TensorRT) is not installed - this is not a JetPack 4.6 system?" >&2
    exit 1
fi
BRANCH="release/$(echo "$TRT_VER" | cut -d. -f1,2)"
WORK="${WORK_DIR:-$HOME/trt_py_build}"
JOBS="${JOBS:-2}"
echo "Python $PYVER | TensorRT $TRT_VER -> branch $BRANCH | work dir $WORK"

# headers: Python (from python itself) and TensorRT's own (libnvinfer-dev)
sudo apt-get install -y "python${PYVER}-dev" cmake git build-essential libnvinfer-dev
PY_INC=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
PY_CFG=$("$PY" -c 'import sysconfig; print(sysconfig.get_config_h_filename())')

mkdir -p "$WORK/ext/python$PYVER/include"
cp -r "$PY_INC/." "$WORK/ext/python$PYVER/include/"
cp "$PY_CFG" "$WORK/ext/python$PYVER/include/pyconfig.h"

[ -d "$WORK/ext/pybind11" ] || git clone --depth 1 -b v2.9.2 https://github.com/pybind/pybind11 "$WORK/ext/pybind11"
[ -d "$WORK/TensorRT" ] || git clone --depth 1 -b "$BRANCH" https://github.com/NVIDIA/TensorRT "$WORK/TensorRT"
if [ "${FULL_SUBMODULES:-0}" = 1 ]; then
    git -C "$WORK/TensorRT" submodule update --init --recursive --depth 1
else
    git -C "$WORK/TensorRT" submodule update --init --depth 1 parsers/onnx
fi

cd "$WORK/TensorRT/python"
sed -i "s/make -j[0-9]*/make -j$JOBS/" build.sh          # 2 GB RAM: few parallel jobs
rm -rf build
TRT_OSSPATH="$WORK/TensorRT" EXT_PATH="$WORK/ext" \
TARGET=aarch64 TARGET_ARCHITECTURE=aarch64 \
PYTHON_MAJOR_VERSION=3 PYTHON_MINOR_VERSION="$MINOR" \
CMAKE_EXTRA_FLAGS="-DCMAKE_SYSTEM_PROCESSOR=aarch64" \
    bash ./build.sh

WHL=$(ls build/dist/tensorrt-*-cp3"$MINOR"-*.whl | head -n 1)
case "$WHL" in
    *x86_64*)   # known build.sh quirk: right binary, wrong platform tag in the name
        SO=$(find build -name 'tensorrt*.so' | head -n 1)
        file "$SO" | grep -q aarch64 || { echo "built for the wrong CPU: $SO" >&2; exit 1; }
        mv "$WHL" "${WHL/x86_64/aarch64}"
        WHL="${WHL/x86_64/aarch64}" ;;
esac
"$PY" -m pip install --user --no-deps --force-reinstall "$WHL"     # --no-deps: keep numpy

cd ~
"$PY" -c "import tensorrt as trt; print('tensorrt', trt.__version__, 'OK for Python $PYVER')"
