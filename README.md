# 在 8 张 H20-3e 上部署 GLM-5.3-Flash

使用 SGLang v1.0.0 和 HiCache。两个 Bash 脚本分别在宿主机和容器内运行。已有容器时从第 2 步开始。脚本默认使用 GPU 0–7、宿主机回环地址和端口 30000，服务在前台运行。

## 1. 在宿主机创建容器

使用已安装 Docker、NVIDIA Container Toolkit 和兼容驱动的 Linux 主机。将仓库放在 /home 下，例如 /home/h20-sglang-deploy。模型权重另行准备。

```bash
cd /home/h20-sglang-deploy
docker pull lmsysorg/sglang:v1.0.0
bash start_h20_container.sh lmsysorg/sglang:v1.0.0 sglang-h20
docker exec -it sglang-h20 bash
```

容器脚本沿用特权模式、宿主机网络和可写挂载（/home、/mnt、/tmp、/root/.cache），只适用于可信的独占测试机。容器的 /dev/shm 上限为 256 GiB，HiCache 主机池另外占用 DRAM。

## 2. 在容器内启动服务

用实际模型目录替换示例路径。目录需包含 config.json、分词器、处理器和完整的 safetensors 分片。脚本启用了 --trust-remote-code，仅使用可信模型文件。

```bash
cd /home/h20-sglang-deploy
nvidia-smi
free -h
df -h /dev/shm
bash start_glm53_hicache.sh /mnt/models/GLM-5.3-Flash
```

脚本会尝试将当前进程的 memlock 提高至 unlimited，检查权重、版本、GPU 数和 cgroup 内存上限。命令行路径优先于 MODEL_PATH，默认路径为 /mnt/models/GLM-5.3-Flash。服务日志追加到当前目录的 logs/glm53_hicache.log。

```bash
# 仅预览命令，不启动服务
DRY_RUN=1 bash start_glm53_hicache.sh /mnt/models/GLM-5.3-Flash

# 可选，调整端口和日志目录
PORT=30001 LOG_PATH=/tmp/glm-logs bash start_glm53_hicache.sh /mnt/models/GLM-5.3-Flash
```

## 3. 在宿主机另开终端验证

```bash
curl -fsS http://127.0.0.1:30000/health
curl -fsS http://127.0.0.1:30000/v1/models
curl -fsS http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"北京是中国的","sampling_params":{"temperature":0,"max_new_tokens":1,"ignore_eos":true}}'
```

检查响应的 meta_info.completion_tokens 是否为 1。首次请求只检查服务可用性。验证 DRAM 回读还需先写入前缀、驱逐显存中的对应缓存，再检查 cached_tokens_details.host 大于 0 且 device 为 0。使用 Ctrl+C 停止前台服务，容器可继续复用。

## 配置与排查

| 参数 | 默认值 |
|---|---|
| 张量并行 | TP8 |
| 主机缓存预算 | 每个 rank 128 GB，8 卡合计约 954 GiB，另留系统和运行时空间 |
| HiCache | write_through、kernel、page_first |
| DSA 预填充和解码 | TileLang |
| 上下文 / 总 token 池上限 | 69632 / 294912 |
| 并发上限 / 预填充分块 | 4 / 4096 |
| 静态显存比例 | 0.80 |
| CUDA Graph | 预填充和解码均关闭 |

若 memlock 提升失败，检查容器启动参数和 ulimit -Hl。若内存分配失败，检查主机 MemAvailable、容器上限和服务日志中的各池分配量。GPU 空闲显存不足时，先核对其他任务占用。

本仓库只提供 GLM 服务部署。目标节点的权重加载和 HiCache 回读仍需实机验证。

参考 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) 与 [HiCache 配置源码](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/memory.py)。
