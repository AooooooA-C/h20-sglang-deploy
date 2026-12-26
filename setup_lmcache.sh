#!/usr/bin/env bash
# 创建独立 Python 环境，安装固定版本的 LMCache 并检查依赖和 GPU。
set -euo pipefail
venv=${LMCACHE_VENV:-/opt/sglang100-lmcache059}
[[ "$venv" = /* && "$venv" != / ]] || exit 2
python3 -m venv --system-site-packages "$venv"
export PATH="$venv/bin:$PATH"
python3 - <<'PY' > "$venv/engine.constraints"
from importlib.metadata import version
if version("sglang").split("+")[0] != "1.0.0":
    raise SystemExit("Expected SGLang 1.0.0")
for name in ("torch", "sglang", "transformers"):
    print(name + "==" + version(name))
PY
cat "$venv/engine.constraints"
if [[ ${BUILD_FROM_SOURCE:-0} == 1 ]] || ! python3 -c 'import torch,sys; sys.exit(torch.__version__.split("+")[0]!="2.14.0" or torch.version.cuda!="13.0")'; then
    command -v nvcc || { echo "Source build needs CUDA toolkit (nvcc)"; exit 1; }
    export MAX_JOBS=${MAX_JOBS:-8} TORCH_CUDA_ARCH_LIST=9.0
    python3 -m pip install ninja 'packaging>=24.2' 'setuptools>=77.0.3,<81' 'setuptools_scm>=8' grpcio==1.78.0 grpcio-tools==1.78.0 wheel
    # Force rebuilding only LMCache, even after installing a wheel of the same version.
    python3 -m pip install --no-cache-dir --force-reinstall --no-deps --no-build-isolation \
        'lmcache @ git+https://github.com/LMCache/LMCache.git@v0.5.9'
    package='lmcache==0.5.9'
    extra=()
else
    package='lmcache==0.5.9'
    extra=(--only-binary=lmcache)
fi
python3 -m pip install -c "$venv/engine.constraints" "${extra[@]}" "$package"
bash "$(dirname "$0")/start_glm53_lmcache.sh" --verify
