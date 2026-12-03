#!/usr/bin/env bash
# TensorRT FP16 engines from the .onnx models, built ON the Jetson: an engine only runs
# on the GPU and the TensorRT version that built it (never copy one from another
# machine, and rebuild after a JetPack update or a model change).
#
#   main_ros/scripts/jetson/build_engines.sh                      # every model
#   main_ros/scripts/jetson/build_engines.sh logos_yolo11n.onnx   # just one
#
# ~3-10 min per model on a Nano. Close the robot stack first (RAM).
# Environment: MODELS_DIR (default main_ros/main_ros/vision/models),
#              WORKSPACE_MB (default 256), TACTICS (default -CUBLAS,-CUBLAS_LT,-CUDNN:
#              TensorRT's own kernels only, so cuBLAS and cuDNN need not be loaded at run
#              time - a lot of RAM on a 2 GB board; set TACTICS= to allow them).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${MODELS_DIR:-$HERE/../../main_ros/vision/models}"
WORKSPACE_MB="${WORKSPACE_MB:-256}"
TACTICS="${TACTICS--CUBLAS,-CUBLAS_LT,-CUDNN}"

TRTEXEC="${TRTEXEC:-$(command -v trtexec || true)}"
if [ -z "$TRTEXEC" ]; then           # JetPack installs it with libnvinfer-bin, off the PATH
    TRTEXEC=$(dpkg -L libnvinfer-bin 2>/dev/null | grep '/trtexec$' | head -n 1 || true)
fi
if [ -z "$TRTEXEC" ] || [ ! -x "$TRTEXEC" ]; then
    echo "trtexec not found (package libnvinfer-bin); set TRTEXEC=/path/to/trtexec" >&2
    exit 1
fi

cd "$MODELS"
if [ $# -gt 0 ]; then MODELS_LIST=("$@"); else MODELS_LIST=(*.onnx); fi
for onnx in "${MODELS_LIST[@]}"; do
    engine="${onnx%.onnx}.engine"
    echo "=== $onnx -> $engine"
    args=(--onnx="$onnx" --saveEngine="$engine.tmp" --fp16 --workspace="$WORKSPACE_MB" --duration=3)
    [ -n "$TACTICS" ] && args+=(--tacticSources="$TACTICS")
    if "$TRTEXEC" "${args[@]}" > "$engine.log" 2>&1; then
        mv "$engine.tmp" "$engine"
        grep -E "GPU Compute Time|Throughput" "$engine.log" | head -n 2 || true
        echo "    ok ($(du -h "$engine" | cut -f1)); full log: $MODELS/$engine.log"
    else
        rm -f "$engine.tmp"
        echo "    FAILED - last lines of $MODELS/$engine.log:" >&2
        tail -n 15 "$engine.log" >&2
        exit 1
    fi
done
