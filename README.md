# 单机 8 × H20-3e 部署 GLM-5.3-Flash

SGLang v1.0.0 + HiCache，每卡主机缓存预算 128 GB。服务默认允许同时运行 **8 条请求**，启动一次即可对比并发 1 和 8。

准备好带 NVIDIA Container Toolkit 的 Linux 独占测试机，将本仓库放在 `/home` 或 `/mnt` 下，可信模型权重放在 `/home/models/GLM-5.3-Flash`。从仓库根目录开始。已有容器可直接在容器内从第 2 步开始。

## 1. 启动 Docker 容器

在宿主机运行，脚本会创建并进入 `sglang-h20`，工作目录仍是本仓库。

```bash
bash start_h20_container.sh
```

容器使用 `lmsysorg/sglang:v1.0.0`、特权模式和宿主机网络，允许写入宿主机的 /home、/mnt、/tmp、/root/.cache。仅在可信测试机上运行。后续操作均在同一容器内执行。

## 2. 打补丁

先停止旧服务。看到 `Verified /flush_hbm_cache and ADMIN_OPTIONAL` 即可继续。已安装旧版补丁时，此命令会自动升级，重启服务后生效。

```bash
bash patch_hbm.sh
```

补丁增加只驱逐 HBM 的管理接口，保留已有 DRAM 备份。重建容器后需重新安装。[实现与回退说明](hbm/README.md)

## 3. 启动服务

```bash
bash start_glm53_hicache.sh --background --no-admin-key
```

默认地址为 `http://127.0.0.1:10010`。脚本打印日志路径和跟踪命令。等待日志出现 `The server is fired up and ready to roll!`。后台启动返回提示符时，模型可能还在加载。

本机启动参数 `--no-admin-key` 会让新服务忽略终端中遗留的管理员密钥，只允许监听本机。若已启动的服务在 `/flush_cache` 返回 401，先正常停止旧服务，再执行上面的启动命令。只换压测终端不会改变运行中的服务。请勿把免密服务暴露到不可信网络。

## 4. 测性能

**仅在独占实例运行。每组测试开始时会清空整个实例的 HBM 和 DRAM 缓存。**

```bash
bash run_benchmark.sh --allow-flush
```

脚本先检查服务，再跑 **18 组**。每组预热 1 批，正式测 104 条，结果写入 `results/时间戳/summary.csv`。需要 Python 3.9+ 和 aiohttp 3.9+。

| 输入 | 输出 | 客户端并发 | 缓存场景 |
|---|---|---|---|
| 4K、32K、64K | 1 token | 1、8 | 未命中、HBM 命中、DRAM 命中 |

<details>
<summary>可选操作与故障排查</summary>

| 需求 | 命令或处理方式 |
|---|---|
| 查看服务参数、最新日志的 TP0 缓存分配和服务 PID | `bash run_benchmark.sh --status` |
| 仅验证 HBM 和 DRAM 回读，会驱逐 HBM | `bash run_benchmark.sh --check` |
| 先跑一小组 | `bash run_benchmark.sh --allow-flush --input-len 4096 --concurrency 1 --num-prompts 3` |
| 指定其他权重路径 | 在启动命令末尾加上模型目录 |
| 预览启动参数 | `DRY_RUN=1 bash start_glm53_hicache.sh` |
| 停止服务 | 核对最新日志中的 SERVER_PID 和进程命令后，向该 PID 发送 SIGTERM。不要误停启动脚本。 |
| 检查或回退补丁 | `bash patch_hbm.sh check` 或停服后执行 `bash patch_hbm.sh revert` |

脚本会尝试将当前进程的 memlock 提高至 unlimited，检查权重、版本、GPU 数和 cgroup 内存上限。命令行路径优先于 MODEL_PATH，默认路径为 /home/models/GLM-5.3-Flash。每次启动单独写入 `logs/glm53_hicache_年月日_时分秒_进程号.log`。文件名使用容器时间，脚本打印实际路径。

日志末尾的 EXIT 行记录预检查或服务阶段、退出码及启动脚本收到的信号。前台 Ctrl+C 通常对应 SIGINT，服务自行处理信号后也可能返回 0。后台应停止 SERVER_PID 对应的进程，保留启动脚本以记录退出状态。若启动脚本被 SIGKILL 强制终止、容器突然停止或日志无法写入，可能没有 EXIT 行。

| 接口 | 如何判断 |
| --- | --- |
| `/health` | 应显示 `health HTTP 200`。SGLang v1.0.0 成功时响应正文为空，省去 `-w` 时可能看不到任何输出。 |
| `/v1/models` | 检查 `data[0].id` 为 `GLM-5.3-Flash`，本配置的 `max_model_len` 为 69632。 |
| `/generate` | 检查 `meta_info.completion_tokens` 为 1。一次实测中输入为 3 tokens，输出“首都”对应 1 token。具体文字可变。 |

短请求返回 `cached_tokens: 0` 和 `cached_tokens_details: null` 属于正常情况。没有命中时 SGLang 不提供分层计数，无法据此判断 HiCache 是否启用。用 `--check` 验证长前缀。首次请求的延迟不作为稳态压测结果。验证期间保持服务运行，Ctrl+C 会停止前台服务。

</details>

## 压测结果分析

8 条无共享前缀的 64K 输入合计 524,288 tokens。按每条再留 1 个输出位置估算为 524,296 tokens。启动脚本默认将 GPU 池上限设为 589,824，给页对齐和调度留余量。该配置有待实机验证。启动后用 `/server_info` 检查实际容量，并重新核对主机池分配。下方历史实测容量仅对应原配置。

并发 8 不保证单次前向计算恰好有 8 条请求。SGLang 会动态调度，且长输入按 4,096 token 分块预填充。输出只有 1 token 时尤其要区分客户端并发与实际批大小。若要对比服务端限流，分别设置 `MAX_RUNNING_REQUESTS=1` 和 `8` 并重启，保持客户端负载和 token 上限一致。

`--check` 的复用请求包含 4,096 个共享 token 和 256 个新 token，完整复用时命中率为 94.12%。该脚本用于检查命中来源，不统计 90% 命中场景的性能。

只测未命中与显存命中时指定 `--cache-source cold hbm`，省略 `--hit-ratio`。显式传入的 0 总会生成 cold 组，正比例用于选中的 hbm 和 dram 组。Python 脚本单独运行时每组默认 100 条，Bash 入口使用 104 条，建议选并发数的整倍数，否则最后一批并发较低，记录在 last_batch。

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

## 实机启动记录与缓存容量

以下记录来自原配置（并发上限 4，GPU token 池 294,912）。新默认配置的分配量请用 `bash run_benchmark.sh --status` 复核。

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

下表将每层的 KV token 容量除以输入长度并向下取整，仅估算能存放多少条互不共享的完整输入。未计输出、页对齐、Mamba 检查点和调度开销。这次实测的运行并发上限为 4。

| 单条输入 | L1 可存放的输入数 | L2 可存放的输入数 |
|---|---:|---:|
| 4K（4,096 tokens） | 72 | 501 |
| 32K（32,768 tokens） | 9 | 62 |
| 64K（65,536 tokens） | 4 | 31 |

**验证 DRAM 命中**  连续重复一条 64K 请求可能直接命中 GPU。先预热目标前缀，等待写入主机池，再调用 `/flush_hbm_cache`。旧版探针的 `--evict` 则用不同前缀的请求对 GPU 池施加容量压力。最后重发带目标前缀的请求，检查 `/generate` 返回的 `meta_info.cached_tokens_details`。仅当 `device=0`、`host` 达到目标且 `storage` 为 0 或缺省时，才将该次复用归为纯 DRAM 命中。测试 90% 时，按整组的 `Σ host / Σ prompt_tokens` 核验，预热和驱逐请求不参与统计。

## 当前默认配置与排查

| 参数 | 默认值 |
|---|---|
| 张量并行 | TP8 |
| 主机缓存预算 | 每个 rank 128 GB，8 卡合计约 954 GiB，另留系统和运行时空间 |
| HiCache | write_through、kernel、page_first |
| DSA 预填充和解码 | TileLang |
| 上下文 / 总 token 池上限 | 69632 / 589824 |
| 并发上限 / 预填充分块 | 8 / 4096 |
| 静态显存比例 | 0.80 |
| CUDA Graph | 预填充和解码均关闭 |

若 memlock 提升失败，检查容器启动参数和 ulimit -Hl。若内存分配失败，检查主机 MemAvailable、容器上限和服务日志中的各池分配量。GPU 空闲显存不足时，先核对其他任务占用。

参考 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) 与 [HiCache 配置源码](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/memory.py)。
