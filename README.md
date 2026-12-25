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

脚本会尝试将当前进程的 memlock 提高至 unlimited，检查权重、版本、GPU 数和 cgroup 内存上限。命令行路径优先于 MODEL_PATH，默认路径为 /mnt/models/GLM-5.3-Flash。每次启动单独写入 `logs/glm53_hicache_年月日_时分秒_进程号.log`。文件名使用容器时间，脚本打印实际路径。

```bash
# 仅预览命令，不启动服务
DRY_RUN=1 bash start_glm53_hicache.sh /mnt/models/GLM-5.3-Flash

# 可选，后台启动。与前台启动二选一。
PORT=10010 bash start_glm53_hicache.sh --background /mnt/models/GLM-5.3-Flash
```

前台服务就绪后会继续等待请求，按 Ctrl+C 会中断服务。后台模式用 nohup 脱离终端，返回提示符只表示已提交启动任务。容器必须保持运行。可用 HOST 指定监听地址，默认仅本机访问。若设置了 HOST 或 PORT，后面的 curl 也要使用对应地址和端口。

```bash
# 也可以直接使用启动时打印的具体日志路径
log=$(ls -t "${LOG_PATH:-$PWD/logs}"/glm53_hicache_*.log | head -n 1)
tail -f "$log"    # 这里按 Ctrl+C 只退出日志跟踪
curl -i --noproxy '*' http://127.0.0.1:10010/health

# 停止后台服务前先核对当前日志中的 SERVER_PID 和进程命令
grep SERVER_PID "$log"
# 例如 SERVER_PID=12345 时，在同一容器内执行
# ps -p 12345 -o pid,args
# kill -TERM 12345
```

日志末尾的 EXIT 行记录预检查或服务阶段、退出码及启动脚本收到的信号。前台 Ctrl+C 通常对应 SIGINT，服务自行处理信号后也可能返回 0。后台应停止 SERVER_PID 对应的进程，保留启动脚本以记录退出状态。若启动脚本被 SIGKILL 强制终止、容器突然停止或日志无法写入，可能没有 EXIT 行。

### 对比客户端并发 1 和 8

默认 `MAX_RUNNING_REQUESTS=4`，服务端最多同时运行 4 个请求。若要比较客户端并发 1 和 8，先停掉旧服务，再按以下配置启动一次。两组测试保持服务端参数一致，只改变客户端同时在途的请求数。

```bash
PORT=10010 MAX_RUNNING_REQUESTS=8 MAX_TOTAL_TOKENS=589824 \
    bash start_glm53_hicache.sh --background /mnt/models/GLM-5.3-Flash
```

8 条无共享前缀的 64K 输入合计 524,288 tokens。按每条再留 1 个输出位置估算为 524,296 tokens。这里建议将 GPU 池上限设为 589,824，给页对齐和调度留余量。该配置有待实机验证。启动后用 `/server_info` 检查实际容量，并重新核对主机池分配。第 4 节的实测容量仅对应原配置。

并发 8 不保证单次前向计算恰好有 8 条请求。SGLang 会动态调度，且长输入按 4,096 token 分块预填充。输出只有 1 token 时尤其要区分客户端并发与实际批大小。若要对比服务端限流，分别设置 `MAX_RUNNING_REQUESTS=1` 和 `8` 并重启，保持客户端负载和 token 上限一致。

## 3. 在宿主机另开终端验证

将 BASE 改成实际监听地址和端口，末尾不加 `/v1`。以下三条命令检查服务是否可用。

```bash
BASE=http://127.0.0.1:30000
curl --noproxy '*' -fsS -o /dev/null -w 'health HTTP %{http_code}\n' "$BASE/health"
curl --noproxy '*' -fsS "$BASE/v1/models" | python3 -m json.tool
curl --noproxy '*' -fsS "$BASE/generate" \
  -H 'Content-Type: application/json' \
  -d '{"text":"北京是中国的","sampling_params":{"temperature":0,"max_new_tokens":1,"ignore_eos":true}}' |
  python3 -m json.tool
```

| 接口 | 如何判断 |
| --- | --- |
| `/health` | 应显示 `health HTTP 200`。SGLang v1.0.0 成功时响应正文为空，省去 `-w` 时可能看不到任何输出。 |
| `/v1/models` | 检查 `data[0].id` 为 `GLM-5.3-Flash`，本配置的 `max_model_len` 为 69632。 |
| `/generate` | 检查 `meta_info.completion_tokens` 为 1。一次实测中输入为 3 tokens，输出“首都”对应 1 token。具体文字可变。 |

短请求返回 `cached_tokens: 0` 和 `cached_tokens_details: null` 属于正常情况。没有命中时 SGLang 不提供分层计数，无法据此判断 HiCache 是否启用。下节用长前缀验证缓存。首次请求的延迟不作为稳态压测结果。验证期间保持服务运行，Ctrl+C 会停止前台服务。

### 区分 HBM 命中与 DRAM 回读

在仓库目录运行 [check_hicache_hits.py](check_hicache_hits.py)，只依赖 Python 3 标准库。将地址改成服务实际监听的 IP 和端口，末尾不加 `/v1`。

```bash
# 沿用上面已验证的 BASE
# 写入随机前缀后立即复用，观察第二条请求的 HBM 命中数
python3 check_hicache_hits.py "$BASE"

# 仅在空闲测试节点运行，长请求会驱逐现有 GPU 缓存
python3 check_hicache_hits.py "$BASE" --evict
```

默认模式打印两条请求的实际命中数，第二条的 `HBM=4096` 表示完整复用了显存中的前缀。`--evict` 模式会重新预热，再根据 GPU 池容量发送多条最长 64K 的独立请求。最后一次请求只有在 `HBM=0`、`DRAM=4096`、`storage=0` 时才输出 PASS。若未通过，先检查最后一行的分层计数，区分显存残留和未命中重算。

复用请求包含 4,096 个共享 token 和 256 个新 token，完整复用时命中率为 94.12%。该脚本用于检查命中来源，不统计 90% 命中场景的性能。

### 用管理接口驱逐 HBM，省去长请求

可选的 [POST /flush_hbm_cache 与回读验证](hbm/README.md) 需要重启服务并显式开启。它会驱逐整个实例可回收的 GPU 前缀及关联状态，保留已有的 HiCache 主机池。仅在独占压测实例使用。请勿用原生 `/flush_cache` 替代，后者也会重置 DRAM 缓存。

在容器内停止服务后，从本仓库根目录执行 `bash patch_hbm.sh`。脚本自动定位 SGLang v1.0.0 源码并校验补丁。用 `bash patch_hbm.sh check` 检查状态，用 `bash patch_hbm.sh revert` 回退。打补丁后按[启动说明](hbm/README.md)设置管理员密钥，保持 `ENABLE_HBM_FLUSH=0` 避免重复加载。

### 对比未命中、HBM 命中和 DRAM 命中

`benchmark_prefix_cache.py` 独立生成 token 序列，只依赖 Python 3.9+ 和 aiohttp 3.9+。使用独占测试实例。**每组开始都会调用 /flush_cache 清空整个实例的 HBM 和 DRAM 前缀缓存**，因此必须显式传入 `--allow-flush`。DRAM 场景还需按 [扩展说明](hbm/README.md) 选择源码补丁或临时加载方式启用接口，并在客户端使用与服务相同的 SGLANG_ADMIN_API_KEY。仅对可信地址发送管理请求。

```bash
# 在容器内执行，按实际监听地址调整 BASE
BASE=http://127.0.0.1:10010
python3 -c 'import aiohttp; print(aiohttp.__version__)'
# 如未安装，执行 python3 -m pip install 'aiohttp>=3.9,<4'

# 先验证 4K、单并发的三种路径
python3 benchmark_prefix_cache.py --base-url "$BASE" --allow-flush \
  --input-len 4096 --concurrency 1 --num-prompts 3

# 18 组正式对比。先按上文配置 MAX_RUNNING_REQUESTS=8 和 MAX_TOTAL_TOKENS=589824
python3 benchmark_prefix_cache.py --base-url "$BASE" --allow-flush \
  --input-len 4096 32768 65536 --output-len 1 --concurrency 1 8 \
  --cache-source cold hbm dram --hit-ratio 0 0.9 \
  --num-prompts 104 --warmup-batches 1 --seed 42
```

只测未命中与显存命中时指定 `--cache-source cold hbm`，省略 `--hit-ratio`。显式传入的 0 总会生成 cold 组，正比例用于选中的 hbm 和 dram 组。每组默认 100 条，建议选并发数的整倍数，否则最后一批并发较低，记录在 last_batch。

同一 seed、长度和样本编号对应相同的完整输入，各样本前缀独立。cold 直接发送，hbm 每批先写入前缀，dram 每批先写入前缀再调用 /flush_hbm_cache。每条正式请求和预热批次均检查实际命中来源、数量和输出长度。出现混合命中、命中数不符或驱逐失败时停止，不将该组计入汇总。请先检查 requests.jsonl 末批及服务日志。

| 输入 tokens | 目标 90% 按默认 --align 256 向下对齐 | 对齐后比例 |
| ---: | ---: | ---: |
| 4096 | 3584 | 87.5000% |
| 32768 | 29440 | 89.8438% |
| 65536 | 58880 | 89.8438% |

每次运行写入独立的 `results/时间戳/`。config.json 记录配置，requests.jsonl 包含逐请求计数和 TTFT，summary.csv 与 summary.json 每完成一组就更新。比例列取值为 0 到 1。

- TTFT 从客户端开始发送已序列化的请求到收到首个含输出 token 的 /generate 流事件，包含网络与排队。汇总 Mean、P50、P90、P99，单位毫秒。
- 每批同时发出 C 条请求，等全部流结束再准备下一批。客户端并发与服务端实际调度批大小可能不同。吞吐分母为各正式批次耗时之和，排除构造、预热、重置和驱逐。此指标反映分批请求的吞吐。
- req_s 为请求每秒，input_tok_s 包含命中部分，uncached_input_tok_s 只计未命中输入。每请求输出 1 token，output_tok_s 与 req_s 相等。

## 4. 实机启动记录与缓存容量

2026-12-24，单机 8 张 H20-3e、SGLang v1.0.0、GLM-5.3-Flash、TP8。TP0–TP7 的缓存分配日志一致，随后服务返回 HTTP 200 并报告就绪。**每个 TP rank 的 HiCache 主机池合计约 128.76 GB，整机约 1,030.08 GB。** 这次日志确认了缓存初始化，尚未验证 DRAM 回读、90% 前缀命中率、吞吐或 TTFT。

### L2 · 主机 DRAM

`--hicache-size 128` 为每个 rank 设置 128 GB 预算，供下列缓存池共同使用。以 TP0 为例，其他七个 rank 的日志数值相同。

| 主机缓存池 | 每个 rank | 8 个 rank 合计 | 占比 |
|---|---:|---:|---:|
| KV Cache | 23.14 GB | 185.12 GB | 17.97% |
| DSA Indexer | 0.75 GB | 6.00 GB | 0.58% |
| Mamba 状态 | 104.87 GB | 838.96 GB | 81.45% |
| **合计** | **128.76 GB** | **1,030.08 GB** | **100%** |

Mamba 状态占主机池的 81.45%，因此只看 KV 的 23.14 GB 会低估 HiCache 的总分配量。三项日志相加比每个 rank 的预算多约 0.76 GB。以上按日志显示精度汇总，无法据此确定偏差来源或进程实际驻留内存。

### L1 · GPU 显存

| GPU 缓存项 | 每张卡 | 8 卡合计 |
|---|---:|---:|
| KV Cache（BF16） | 3.20 GiB | 25.60 GiB |
| Mamba Conv State | 0.49 GiB | 3.92 GiB |
| Mamba SSM State | 14.00 GiB | 112.00 GiB |
| **上述三项小计** | **17.69 GiB** | **141.52 GiB** |

小计不含模型权重、运行时工作区和日志未单列的其他显存。v1.0.0 的 [GPU 缓存源码](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/memory_pool.py#L120) 以 2³⁰ 字节为单位，日志标作 GB，表中按 GiB 标注。[主机池源码](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/pool_host/base.py#L524-L527) 则以 10⁹ 字节为 1 GB。

### 逻辑容量与测试设计

| 容量指标 | L1 GPU | L2 DRAM | L2 / L1 |
|---|---:|---:|---:|
| KV token 数 | 294,912 | 2,054,144 | 6.97 倍 |
| Mamba 状态槽位 | 842 | 5,683 | 6.75 倍 |

TP8 的各 rank 共同处理同一批序列。物理内存可以跨 rank 相加，逻辑 token 数和状态槽位不能再乘以 8。两层可能保存相同前缀，也不能直接相加得到唯一前缀容量。

下表将每层的 KV token 容量除以输入长度并向下取整，仅估算能存放多少条互不共享的完整输入。未计输出、页对齐、Mamba 检查点和调度开销。服务的运行并发上限仍为 4。

| 单条输入 | L1 可存放的输入数 | L2 可存放的输入数 |
|---|---:|---:|
| 4K（4,096 tokens） | 72 | 501 |
| 32K（32,768 tokens） | 9 | 62 |
| 64K（65,536 tokens） | 4 | 31 |

**如何验证 DRAM 命中**：连续重复一条 64K 请求可能直接命中 GPU。先预热目标前缀，等待写入主机池，再用不同前缀的请求对 GPU 池施加容量压力。最后重发带目标前缀的请求，检查 `/generate` 返回的 `meta_info.cached_tokens_details`。仅当 `device=0`、`host` 达到目标且 `storage` 为 0 或缺省时，才将该次复用归为纯 DRAM 命中。测试 90% 时，按整组的 `Σ host / Σ prompt_tokens` 核验，预热和驱逐请求不参与统计。

### 复核本次启动

在容器中进入启动脚本的工作目录。以下命令选用最新日志，只取 TP0 的缓存记录，避免把其他 rank 重复相加。复核旧版脚本时可将 log 设为原来的 logs/glm53_hicache.log。

```bash
log=$(ls -t "${LOG_PATH:-$PWD/logs}"/glm53_hicache_*.log | head -n 1)
awk '/TP0 PID/ && /Mamba Cache is allocated/ {out=""}
     /TP0 PID/ && /Mamba Cache is allocated|KV Cache is allocated|hierarchical KV host pool|host memory for DSA indexer|host memory for hierarchical Mamba cache/ {out=out $0 ORS}
     END {printf "%s", out}' "$log"

curl -fsS http://127.0.0.1:30000/server_info | python3 -c '
import json, sys
d = json.load(sys.stdin)
for key in ("tp_size", "enable_hierarchical_cache", "hicache_size",
            "hicache_write_policy", "hicache_io_backend", "hicache_mem_layout",
            "max_running_requests", "max_total_num_tokens", "page_size", "mamba_radix_cache_strategy",
            "mamba_track_interval"):
    print(key, d.get(key))
'
```

## 5. 配置与排查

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

参考 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) 与 [HiCache 配置源码](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/memory.py)。
