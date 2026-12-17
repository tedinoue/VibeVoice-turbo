#!/bin/bash
# Build libvvnative.so against the cuBLAS that PyTorch ships in the venv, so the process loads one cuBLAS.
# usage: native/build.sh [VENV]   (default ~/venvs/vibevoice); ARCH=sm_86 for the RTX 3060
set -e
VENV=${1:-$HOME/venvs/vibevoice}; HERE=$(cd "$(dirname "$0")" && pwd)
BL=$(ls -d $VENV/lib/python3*/site-packages/nvidia/cublas/lib | head -1)
nvcc -O3 -std=c++17 -arch=${ARCH:-sm_86} -shared -Xcompiler -fPIC "$HERE/vvnative.cu" -o "$HERE/libvvnative.so" -L"$BL" -l:libcublas.so.12
echo "built $HERE/libvvnative.so against $BL"
