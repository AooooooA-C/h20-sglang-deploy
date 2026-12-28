# H20 单机 8 卡 · SGLang 原生 Benchmark

`native-benchmark` 分支只保留一种性能测试方式。客户端直接调用 [SGLang v1.0.0 serving.py](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/benchmark/serving.py) 的 `async_request_sglang_generate` 和 `calculate_metrics`。本仓库控制前缀、分批并发、清缓存和结果校验。四种组合都需要在 H20 上验证，文末的旧日志仅用于解释 GLM 内存分配。

| 模型 | HiCache | LMCache | 默认权重路径 |
|---|---|---|---|
| GLM-5.3-Flash | TP8，TileLang | TP8，TileLang | `/home/models/GLM-5.3-Flash` |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) | TP8，dsv4 | TP8，dsv4 | `/home/models/DeepSeek-V4.1-Flash` |

每种组合测 4K、32K、64K 输入 × 并发 1、8 × 冷请求、HBM 目标 90%、DRAM 目标 90%，每请求输出 1 token。每轮 **18 组**，四轮合计 **72 组**。一次只启动一个服务。

## 1. 获取分支并进入容器

在宿主机的 /home 或 /mnt 下单独克隆分支，保留原 main 工作目录。已有容器可在容器内进入同一目录，跳到第 2 步。

```bash
git clone --branch native-benchmark --single-branch https://github.com/AooooooA-C/h20-sglang-deploy.git h20-native
cd h20-native
```

新环境使用以下命令创建并进入 `lmsysorg/sglang:v1.0.0` 容器。容器使用特权、宿主机网络和可写挂载，仅在可信独占节点运行。启动和分词会加载本地模型代码，只使用可信权重。

```bash
bash start_h20_container.sh
```

## 2. 准备缓存后端

先停掉旧服务。在容器的仓库根目录执行，测哪个后端就准备哪个。两者都测可依次执行。

```bash
# HiCache 首次安装或升级 HBM 驱逐补丁。用过 main 版也要升级，支持 DeepSeek 滑动窗口。
bash patch_hbm.sh
```

HiCache 应显示 `Verified /flush_hbm_cache`，详见[补丁说明](hbm/README.md)。仅测试 HiCache 可直接进入第 3 步。

### 方案三 · 复用已有 SGLang v1.0.0 容器

Docker Hub 超时也可以继续使用当前容器。进入仓库根目录，停止旧推理服务。需要能访问 GitHub 和 Python 包源，容器内有 Git、nvcc、C++ 编译器及可写的 /opt。无需删除旧的 `/opt/sglang100-lmcache059`，无需重新打 HiCache 补丁。

```bash
# 更新当前分支，清除曾用于旧方案的环境路径覆盖。
git pull --ff-only
unset LMCACHE_VENV

# 检查原镜像中的 SGLang、Torch、CUDA 和新环境的包可见性，不安装依赖。
bash setup_lmcache.sh --check

# 使用当前 Torch 和 CUDA 为 H20 编译 LMCache 0.5.9，验证原生扩展、连接器和 CLI。
bash setup_lmcache.sh
```

看到 `Verified imports and CLI flags` 后再启动。安装每个新容器执行一次。默认使用 8 个编译任务，如编译内存紧张可运行 `MAX_JOBS=2 bash setup_lmcache.sh`。重建已安装的扩展可使用 `BUILD_FROM_SOURCE=1 bash setup_lmcache.sh`。安装检查失败时保留首个错误和前面的版本输出，不要在原镜像环境里手动降级 grpcio。

脚本从 `/opt/sglang/bin/python3` 读取实际依赖，参考 [LMCache 官方构建](https://github.com/LMCache/LMCache/blob/v0.5.9/docker/Dockerfile.sglang) 从 Git 标签 v0.5.9 编译。额外依赖写入 `/opt/sglang100-lmcache059-mp`。MP 进程优先加载自己的 grpcio 1.78.0，SGLang 进程通过子目录 client 优先加载原镜像的依赖，两边复用原有 Torch。启动脚本自动选择环境，无需 source activate。回到 HiCache 时直接使用原启动脚本。

## 3. 每轮选择一条启动命令

| 本轮要测的服务 | 后台启动命令 |
|---|---|
| GLM + HiCache | `MODEL=glm bash start_hicache.sh --background` |
| GLM + LMCache | `MODEL=glm bash start_lmcache.sh --background` |
| DeepSeek + HiCache | `MODEL=deepseek bash start_hicache.sh --background` |
| DeepSeek + LMCache | `MODEL=deepseek bash start_lmcache.sh --background` |

- 在 `logs/` 中查看本次日志，等待 `The server is fired up and ready to roll!`。前台启动可省略 `--background`。预览命令可在最前面加 `DRY_RUN=1`。
- 默认服务地址为 `127.0.0.1:10010`。如需更换，在启动和压测终端设置相同的 HOST、PORT。自定义权重路径时在两个终端都设置 MODEL_PATH，或压测时加 `--tokenizer /本地权重目录`。
- **切换组合前先执行第 4 步**。测完后，HiCache 给日志中的 SERVER_PID 发送 SIGTERM，LMCache 用启动时打印的 `kill -TERM` 命令停止 LAUNCHER_PID 和两个子进程。核对进程、端口和 GPU 已释放，再启动下一轮。
- 两个基线均设置上下文 69632、总 token 上限 589824、并发上限 8、分块 Prefill 4096、静态显存比例 0.80，关闭 Prefill 和 Decode CUDA Graph。另保留 GLM 专用高吞吐启动脚本供单独实验，勿将该配置与 LMCache 基线直接对比。

## 4. 验证并测性能

在同一容器内运行。**仅在独占实例使用**，检查命中和正式压测都会修改整个实例的缓存。

```bash
# 查看健康状态、模型名、缓存后端和实际容量。
bash run_benchmark_native.sh --status

# 验证冷请求、4096 token 的 HBM 命中和驱逐后的回读。看到 PASS 再继续。
bash run_benchmark_native.sh --check
```

先按本轮后端快速验证 4K、并发 1 的三种场景。确认 `Completed 3/3` 后执行同一行的完整测试。

| 后端 | 快速验证 | 正式压测 |
|---|---|---|
| HiCache | `bash run_benchmark_native.sh --allow-flush --quick` | `bash run_benchmark_native.sh --allow-flush` |
| LMCache | `bash run_benchmark_native.sh --allow-flush --quick --lmcache-dram-only` | `bash run_benchmark_native.sh --allow-flush --lmcache-dram-only` |

正式压测每组预热 1 批、测量 5 批，共 405 条正式请求。完成标志为 `Completed 18/18`。只测某个场景可追加 `--cache-source cold`、`--cache-source hbm` 或 `--cache-source dram`。增加样本可加 `--repeat 10`。若 64K × 8 容量不足，先用 `--input-len 4096 --concurrency 1 8` 定位问题，不把子集当完整结果。

### 按 GPU 容量选择预埋方式

脚本读取 `/server_info` 的 `max_total_num_tokens` 和页大小。HBM 共享预埋预算包括所有独立前缀、预热及正式请求的独立后缀（按页对齐），另给每个并发请求预留一页。它是保守估算，未覆盖 Mamba 状态槽位等独立资源，仍逐请求核对实际命中来源。

- `shared` 表示一次预埋、多批复用。只有共享预埋的 HBM 阶段才会把完整备份留给紧接的同配置 DRAM 阶段。
- `per_batch` 表示预算超过容量。每批（含预热）开始前清空两层并只预埋本批所需前缀。按整组分配的页数不变。DRAM 阶段会重新预埋完整前缀集，若仅预埋这些前缀也放不下，DRAM 同样按批预埋。
- `none` 表示冷请求，无需预埋。每个阶段结束后清理缓存，除非下一阶段复用完整备份。末组和测量异常时也尝试清理。仅用于独占服务，LMCache 会额外调用 `/hicache/storage-backend/clear` 清空共享 MP 缓存，接口确认不代表已独立核实每条数据均已删除。

以 65536 输入、并发 8、页大小 256、预热 1 批和正式 5 批为例，共享预算为 847616 tokens，超过 589824。此时 HBM 预埋 6 × 8 条，正式统计仍是 40 条，组目标 90%。其他默认 HBM 组合仍使用共享预埋。重新预埋会增加整轮耗时。汇总中的 `priming_strategy`、`shared_budget_tokens`、`primed_groups` 分别记录策略、共享预算和实际预埋请求数。`prime_s`、`batch_reset_s`、`evict_s` 分别统计预埋、同阶段批间重置和 DRAM 回读前设备驱逐耗时，均不计入 `measured_s`。

复测 64K 并发 8 的两种命中场景，保留默认预热和 5 批正式请求。LMCache 纯内存配置另加 `--lmcache-dram-only`。

```bash
bash run_benchmark_native.sh --allow-flush --input-len 65536 --concurrency 8 --cache-source hbm dram
```

## 结果解读

每次运行单独写入 `results/时间戳/`。在四轮的 `summary.csv` 或 `summary.json` 中按 model、backend、input_len、concurrency 和 source 对照。保留 `config.json`、逐请求 `requests.jsonl` 和服务日志用于复核。

| 字段 | 含义 |
|---|---|
| mean_ttft_ms、median_ttft_ms、p90_ttft_ms、p95_ttft_ms、p99_ttft_ms | 官方客户端从发请求到首个非空文本的延迟，单位毫秒。样本少时优先看均值和中位数 |
| request_throughput、input_throughput | 每秒请求数、每秒逻辑输入 token 数，包含缓存命中部分，无法据此单独推算 GPU Prefill 算力 |
| output_throughput、total_throughput | 每秒输出 token 数、每秒输入与输出 token 总数。只输出 1 token，不解读 TPOT 和 ITL |
| concurrency、native_concurrency | 客户端每批发出的请求上限、官方按请求耗时计算的平均并发。服务端可能将一批请求拆开调度 |
| measured_s、prime_s、evict_s | 正式各批耗时之和、预埋时间、驱逐时间。仅第一项传入官方统计函数，区别于官方 CLI 连续发压的整轮耗时 |
| planned_ratio、hbm_ratio、dram_ratio、miss_ratio | 按页对齐的计划命中率、实际各层命中率和未命中率，数值范围 0 到 1 |

### 如何保证缓存来源

1. 冷请求使用不同前缀。HBM 先写入独立前缀，再换后缀复用。DRAM 在每批前驱逐本地缓存，按同样的前缀计划回读。独立测试 DRAM 时会自动预埋。按服务页大小分配命中页，4K、256-token 页下交替使用 3584 和 3840 token，目标为整组 90%，快速测试会有取整误差。
2. HiCache 每个 TP rank 预算 128 GB，使用 write_through、kernel、page_first。补丁通过 `/flush_hbm_cache` 回收设备上的 KV 与关联 Mamba 或滑动窗口条目，保留主机缓存。遇到 HTTP 400、422 或混合命中需检查日志和补丁，不能把结果认作纯 DRAM。
3. LMCache MP 使用本机 5556 和管理端口 18080，chunk 256，LRU。全机共享 1024 GB 预算，按 GiB 换算为 953.67431640625，按需分配。原生 `/flush_cache` 重置 SGLang 本地树，MP 进程保留数据，每次运行随机隔离前缀。只有本地纯 DRAM 配置才可传 `--lmcache-dram-only`，它允许把 SGLang 的 storage 回读归入 DRAM，原值见 raw_host、raw_storage。
4. 逐请求核对命中数和来源，缺失有效 TTFT、命中不符或服务报错会停止。保留失败现场，优先看终端首个错误、最近的服务日志和 requests.jsonl。原生入口不再汇总自定义服务端计时字段。

## 实机启动记录与缓存容量

以下记录来自原配置（并发上限 4，GPU token 池 294,912）。新默认配置的分配量请用 `bash run_benchmark_native.sh --status` 复核。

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
