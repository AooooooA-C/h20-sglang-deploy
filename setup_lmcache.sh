#!/usr/bin/env bash
# 方案三：在现有 SGLang 容器内使用原有 Torch 编译 LMCache，不向 /opt/sglang 安装包。
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
base=${SGLANG_PYTHON:-/opt/sglang/bin/python3}
venv=${LMCACHE_VENV:-/opt/sglang100-lmcache059-mp}
[[ -x "$base" && "$venv" = /* && "$venv" != / ]] || { echo "Check SGLANG_PYTHON and LMCACHE_VENV" >&2; exit 2; }
[[ $# == 0 || ( $# == 1 && $1 == --check ) ]] || { echo "Usage: bash $0 [--check]"; exit 2; }
export LMCACHE_VENV="$venv" SGLANG_PYTHON="$base"
unset PIP_TARGET PIP_PREFIX PIP_USER PYTHONHOME
export PYTHONNOUSERSITE=1
"$base" "$dir/lmcache_env.py" "$venv"
export VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH"
py="$venv/bin/python3"
"$py" -m pip --version
"$py" -c 'import torch,sglang; print("Torch", torch.__version__, "CUDA", torch.version.cuda, "SGLang", sglang.__file__)'
if [[ ${1:-} == --check ]]; then
    echo "Environment check passed. No packages installed."
    exit 0
fi
if [[ ${BUILD_FROM_SOURCE:-0} == 1 || ! -x "$venv/bin/lmcache" ]]; then
    command -v nvcc || { echo "CUDA toolkit (nvcc) required"; exit 1; }
    export MAX_JOBS=${MAX_JOBS:-8} TORCH_CUDA_ARCH_LIST=9.0
    pip_install=("$py" -m pip install --no-cache-dir -c "$venv/engine.constraints")
    # v0.5.9 requirements/build.txt. The gRPC pin belongs only to the MP environment.
    "${pip_install[@]}" ninja 'packaging>=24.2' 'setuptools>=77.0.3,<81' 'setuptools_scm>=8' grpcio==1.78.0 grpcio-tools==1.78.0 wheel
    if [[ ${BUILD_FROM_SOURCE:-0} == 1 && -x "$venv/bin/lmcache" ]]; then
        "$py" -m pip uninstall -y lmcache
    fi
    "${pip_install[@]}" --no-build-isolation 'lmcache @ git+https://github.com/LMCache/LMCache.git@v0.5.9'
fi
"$py" -c 'import torch, lmcache.cuda_ops, grpc; print("MP grpcio", grpc.__version__, "native CUDA ops OK")'
bash "$dir/start_lmcache.sh" --verify
bash "$dir/start_glm53_lmcache.sh" --verify
