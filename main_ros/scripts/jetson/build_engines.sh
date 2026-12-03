#!/usr/bin/env bash
# TensorRT FP16 engines from the .onnx models, built ON the Jetson: an engine only runs
# on the GPU and the TensorRT version that built it (never copy one from another
# machine, and rebuild after a JetPack update or a model change).
#
#   main_ros/scripts/jetson/build_engines.sh                      # every model
#   main_ros/scripts/jetson/build_engines.sh logos_yolo11n.onnx   # just one
#
# 5-10 min per model on a Nano, with a running timer; close the robot stack first (RAM).
# An engine newer than its .onnx is kept (already built from it); FORCE=1 rebuilds anyway.
# Environment: MODELS_DIR (default main_ros/main_ros/vision/models), FORCE (default 0),
#              WORKSPACE_MB (default 512), TACTICS (default -CUBLAS_LT,-CUDNN: cuDNN and
#              cuBLAS-LT are never loaded at run time - RAM on a 2 GB board. cuBLAS stays:
#              on the Nano it is TensorRT 8.2's only MatMul for YOLO11's attention block,
#              and without it the build fails with "Could not find any implementation for
#              node .../attn/MatMul". TACTICS= allows everything).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${MODELS_DIR:-$HERE/../../main_ros/vision/models}"
WORKSPACE_MB="${WORKSPACE_MB:-512}"
TACTICS="${TACTICS--CUBLAS_LT,-CUDNN}"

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
pid=""
trap '[ -n "$pid" ] && kill "$pid" 2>/dev/null; rm -f ./*.engine.tmp; echo; echo "interrupted"; exit 130' INT TERM
for onnx in "${MODELS_LIST[@]}"; do
    engine="${onnx%.onnx}.engine"
    if [ "${FORCE:-0}" != 1 ] && [ -f "$engine" ] && [ "$engine" -nt "$onnx" ]; then
        echo "=== $engine is newer than $onnx: kept (FORCE=1 to rebuild)"
        continue
    fi
    echo "=== $onnx -> $engine"
    args=(--onnx="$onnx" --saveEngine="$engine.tmp" --fp16 --workspace="$WORKSPACE_MB" --duration=3)
    [ -n "$TACTICS" ] && args+=(--tacticSources="$TACTICS")
    "$TRTEXEC" "${args[@]}" > "$engine.log" 2>&1 &
    pid=$!
    start=$SECONDS
    while kill -0 "$pid" 2>/dev/null; do
        t=$((SECONDS - start))
        printf '\r    building (TensorRT is timing kernels)... %dm%02ds' $((t / 60)) $((t % 60))
        sleep 5
    done
    echo
    if wait "$pid"; then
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
