#!/usr/bin/env bash
# 在宿主机创建并进入可使用 8 张 H20 的 SGLang 容器。
set -euo pipefail

if (( $# == 0 )); then
    repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
    case "$repo" in
        /home/*|/mnt/*|/tmp/*) ;;
        *) echo "Place the deployment repo under /home or /mnt first." >&2; exit 1 ;;
    esac
    bash "$0" lmsysorg/sglang:v1.0.0 sglang-h20
    exec docker exec -it -w "$repo" sglang-h20 bash
fi
if [[ $# -ne 2 || -z ${1:-} || -z ${2:-} ]]; then
    echo "Usage: bash $0 [<image_name> <container_name>]" >&2
    exit 1
fi

IMAGE_ID="$1"
NAME="$2"

docker run -dit \
    --gpus all \
    --privileged \
    --shm-size 256g \
    --ulimit memlock=-1:-1 \
    --network host \
    -v /root/.cache:/root/.cache \
    -v /tmp:/tmp \
    -v /home:/home \
    -v /mnt:/mnt \
    --name "$NAME" \
    --entrypoint /bin/bash \
    "$IMAGE_ID"
