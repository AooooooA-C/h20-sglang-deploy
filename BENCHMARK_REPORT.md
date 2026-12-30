# GLM-5.3-Flash 与 DeepSeek-V4.1-Flash 前缀缓存性能报告

**单机 8 × H20-3e · SGLang v1.0.0 · HiCache 与 LMCache v0.5.9**

## 1. 结论摘要

在每个模型内部比较 HiCache 和 LMCache，观察冷请求、HBM 命中和 DRAM 命中时的首 token 延迟（TTFT）与输入吞吐。再比较两个模型的变化趋势。表中“—”表示待填，实测为零时填写 0。

| 核心问题 | GLM-5.3-Flash（第 4 节） | DeepSeek-V4.1-Flash（第 5 节） |
|---|---|---|
| 冷请求的基线差异有多大？ | — | — |
| 在 HBM 命中率相当时，客户端 TTFT 相差多少？ | — | — |
| DRAM 命中时，哪个方案首 token 更快、输入吞吐更高？ | — | — |
| 从并发 1 提升到 8 后，64K 输入的排队时间如何变化？ | — | — |

## 2. 共用测试环境与缓存配置

### 2.1 硬件与软件

| 项目 | 统一测试环境 |
|---|---|
| GPU / 单卡显存 | 8 × NVIDIA H20-3e / 143771 MiB |
| 主机 DRAM / 容器共享内存 | 1.8 TiB / 256 GiB |
| 基础镜像 | `lmsysorg/sglang:v1.0.0` |
| 推理引擎 | SGLang 1.0.0 |
| 缓存组件 | SGLang 内置 HiCache / LMCache 0.5.9 MP |

### 2.2 两个模型的缓存对照方案

下表以 GLM 启动脚本为基准，作为两个模型的目标配置。DeepSeek 的实际配置在第 5 节确认。若存在差异，在对应模型的结果中说明。

| 项目 | HiCache | LMCache |
|---|---|---|
| 启用参数 | `--enable-hierarchical-cache` | `--enable-lmcache --lmcache-config-file <yaml>` |
| 缓存进程 | SGLang TP 进程内 | [start_lmcache.sh](start_lmcache.sh) 独立启动 MP |
| DRAM 配置 | GLM 用 `--hicache-size 128`，DeepSeek 用 `--hicache-ratio 2` | `--l1-size-gb 953.67431640625`，全机共享 |
| 全机 DRAM 目标预算 | GLM 为 8 × 128 GB，DeepSeek 按实际页数核算 | 默认 1024 GB，README 示例 512 GB（整机共享） |
| 写入策略 | `--hicache-write-policy write_through` | 脚本未指定 |
| I/O 后端 / 内存布局 | `--hicache-io-backend kernel` / `--hicache-mem-layout page_first` | 脚本未指定 |
| MP 分块 / 淘汰策略 | 不适用 | `--chunk-size 256` / `--eviction-policy LRU` |
| MP 通信 / HTTP 管理端口 | 不适用 | 127.0.0.1 上的 5556 / 18080 |
| DRAM 测试前的处理 | 补丁 `/flush_hbm_cache` 驱逐 HBM | `/flush_cache` 清理 SGLang 本地缓存，保留 MP |

DeepSeek 在核实容量前不能视为等预算对比。实际分配量、可缓存 token 数和状态缓存占用按模型记录。LMCache 的 MP 分块尺寸与 SGLang 的 `page_size` 分别核对。

## 3. 共用测试方法与指标

### 3.1 场景设计

每个模型测试 2 种缓存方案，每种方案包含 3 种输入长度 × 2 档并发 × 3 种缓存来源，共 **18 组**。两个模型合计 **72 组测试，36 组成对比较**。

| 项目 | 统一测试条件 |
|---|---|
| 输入 / 输出 | 4096、32768、65536 token / 1 token，temperature = 0 |
| 客户端并发 | 1、8。服务端上限为 GLM 8、DeepSeek 256，实际调度批次可拆分 |
| 前缀来源 | cold 目标 0%，hbm 目标 90% 来自显存，dram 目标 90% 来自主机内存 |
| 对齐 | 默认按服务端 page_size 对齐，核对 `planned_ratio` 与实际分层命中率 |
| 预热 / 正式 | 每场景预热 1 批，正式 5 批。并发 1 为 5 条，并发 8 为 40 条 |
| 有效性 | 两边输入、并发、命中来源、请求数和预热设置一致。若不一致，记录原因并单独列出 |

### 3.2 执行与校验

使用 [test_benchmark_timing.sh](test_benchmark_timing.sh) 调用仓库的 [Python 压测脚本](benchmark_prefix_cache.py)。两套服务使用相同 GPU 和推理端口，按顺序独占测试。切换前停止上一套服务，释放对应资源。清缓存操作会影响整台推理实例。

先按第 4 或第 5 节启动当前模型的一个后端。确认模型名称、后端和并发上限，并通过命中检查后再压测。若请求出现混合命中或服务断开，保留原始记录，复测通过后再纳入对比。

**HiCache**　先完成 HBM 驱逐补丁安装。服务就绪后依次检查状态、命中来源，再执行完整测试。

```bash
bash test_benchmark.sh --status
bash test_benchmark.sh --check
bash test_benchmark_timing.sh --allow-flush
```

**LMCache**　已独立运行的 MP 可直接复用。正式测试前确认后台内存扩容完成、只启用了本机 DRAM。若启用磁盘或远端后端，不能使用下方的 DRAM 归类选项。

```bash
bash test_benchmark.sh --status
bash test_benchmark.sh --check
bash test_benchmark_timing.sh --allow-flush --lmcache-dram-only
```

### 3.3 指标口径

| 报告列 | 对应字段与含义 |
|---|---|
| 请求数 / HBM % / DRAM % | `requests`、`hbm_ratio × 100`、`dram_ratio × 100`。检查 `storage_ratio` 与 `miss_ratio` |
| TTFT / P50 / P99 | `client_ttft_mean_ms`、`client_ttft_p50_ms`、`client_ttft_p99_ms`。并发 1 默认仅 5 个样本，P99 只作参考 |
| 服务端 TTFT / Prefill / 排队 | `server_ttft_mean_ms`、`prefill_latency_mean_ms`、`queue_time_mean_ms`，均为毫秒 |
| 输入吞吐 / 未命中 tok/s | `input_tok_s` 包含命中前缀，`uncached_input_tok_s` 只统计未命中的输入。两者分母均为正式批次计时之和 `measured_s`，均包含端到端开销 |
| req/s | `req_s`，正式请求数除以 `measured_s`。每条只输出 1 token，本报告不评估持续解码性能 |
| 预埋 / 驱逐开销 | `prime_s`、`evict_s` 单独记录，避免将缓存准备耗时计入正式请求 TTFT |

### 3.4 配对与计算

在同一模型、同一测试配置下，按 `input_len + concurrency + source` 匹配两份 `summary.csv`。先核对实际命中率，再计算变化。H 代表 HiCache，L 代表 LMCache。TTFT 使用客户端均值（ms），输入吞吐单位为 token/s。

- TTFT 降幅 = (H − L) / H × 100%。
- 输入吞吐增幅 = (L − H) / H × 100%。

两项均以 HiCache 为基准，正值表示 LMCache 在该项表现更优。基准为零或缺少有效配对时留空并注明原因。

## 4. GLM-5.3-Flash 测试结果

### 4.1 部署参数与运行记录

服务模型名为 `GLM-5.3-Flash`，默认权重目录为 `/home/models/GLM-5.3-Flash`。下表列出当前脚本默认值，缓存参数见第 2.2 节。

| 参数 | HiCache | LMCache |
|---|---|---|
| 推理启动脚本 | [start_glm53_hicache.sh](start_glm53_hicache.sh) | [start_glm53_lmcache.sh](start_glm53_lmcache.sh) |
| `CUDA_VISIBLE_DEVICES` | 0,1,2,3,4,5,6,7 | 0,1,2,3,4,5,6,7 |
| `--tp-size` | 8 | 8 |
| `--context-length` | 69632 | 69632 |
| `--max-total-tokens` | 589824 | 589824 |
| `--max-running-requests` | 8 | 8 |
| `--chunked-prefill-size` | 4096 | 4096 |
| `--mem-fraction-static` | 0.80 | 0.80 |
| `--dsa-prefill-backend` | tilelang | tilelang |
| `--dsa-decode-backend` | tilelang | tilelang |
| Prefill CUDA Graph（`--disable-prefill-cuda-graph`） | 关闭 | 关闭 |
| Decode CUDA Graph（`--disable-decode-cuda-graph`） | 关闭 | 关闭 |
| `--trust-remote-code` / `--enable-metrics` | 均开启 | 均开启 |
| `--log-level` | info | info |
| KV Cache 实际 dtype | — | — |
| 实测 `page_size` / `max_total_num_tokens` | — | — |
| 实测 `mamba_radix_cache_strategy` / `mamba_track_interval` | — | — |
| 主机内存分配日志 | 每 rank 的 KV / DSA / Mamba 分别为 ____ | MP 已分配 / 上限 ____，扩容完成时间 ____ |
| 本轮参数覆盖或补丁版本 | — | — |

**HiCache 启动**

```bash
bash start_glm53_hicache.sh --background
```

**LMCache 启动**　若已运行符合本轮配置的独立 MP，跳过第一条命令。

```bash
bash start_lmcache.sh --background
bash start_glm53_lmcache.sh --background
```

### 4.2 性能对比

| 结果 | Excel 表格、截图或链接 | 完成情况 |
|---|---|---|
| HiCache 与 LMCache 对比 | — | ____ / 18 组配对 |
| HiCache 明细 | — | ____ / 18 组 |
| LMCache 明细 | — | ____ / 18 组 |

<!-- 在此粘贴 GLM-5.3-Flash 的对比表或图表。明细可直接链接到 Excel 工作表。 -->

### 4.3 结果分析

- **冷请求**　相同输入长度和并发下，两套方案的基线差异为 ____。
- **HBM 命中**　对照平均值、P50 和逐请求记录，主要差异为 ____。
- **DRAM 命中**　在相同实际命中率下，相比 HBM 的额外延迟为 ____。两套方案的输入吞吐差异为 ____。
- **64K 并发 8**　排队与 Prefill 耗时分别为 ____。未达目标命中率、失败或复测的场景为 ____。

**本模型结论**　____

## 5. DeepSeek-V4.1-Flash 测试结果

### 5.1 部署参数与运行记录

[DeepSeek 两套缓存测试](README.md#deepseek) 基于 H200 单机高吞吐配方，已在 H20-3e 跑通。按日志填写实际共享池容量和客户端超时。对比结果见 `results/dsv41/comparison.csv`。

| 参数 | HiCache | LMCache |
|---|---|---|
| 服务模型名 / 权重目录 | DeepSeek-V4.1-Flash / `/home/models/DeepSeek-V4.1-Flash` | 同左 |
| 推理启动脚本 | [start_dsv41_hicache.sh](start_dsv41_hicache.sh) | [start_dsv41_lmcache.sh](start_dsv41_lmcache.sh) |
| `CUDA_VISIBLE_DEVICES` / `--tp-size` | 0,1,2,3,4,5,6,7 / 8 | 同左 |
| 上下文 / 总 token 上限 | 自动 / 自动 | 自动 / 589824 |
| LMCache 客户端操作超时 | 不适用 | 默认 900 秒，README 示例 3600 秒（含 KV 注册） |
| 服务端并发上限 / Prefill 分块 | 256 / 引擎决定 | 同左 |
| `--mem-fraction-static` | 0.80 | 0.80 |
| `--attention-backend` | dsv4 | dsv4 |
| `--ep-size` / `--moe-runner-backend` | 8 / flashinfer_mxfp4 | 同左 |
| Prefill / Decode CUDA Graph | 引擎决定 / 捕获上限 64 | 同左 |
| 推理与工具调用解析器 | auto / auto | 同左 |
| KV Cache 实际 dtype | — | — |
| 实测 `page_size` / `max_total_num_tokens` | — | — |
| 主机内存实际分配量 / 上限 | — | — |
| 与第 2.2 节的差异及补丁版本 | — | — |

### 5.2 性能对比

| 结果 | Excel 表格、截图或链接 | 完成情况 |
|---|---|---|
| HiCache 与 LMCache 对比 | — | ____ / 18 组配对 |
| HiCache 明细 | — | ____ / 18 组 |
| LMCache 明细 | — | ____ / 18 组 |

<!-- 在此粘贴 DeepSeek-V4.1-Flash 的对比表或图表。明细可直接链接到 Excel 工作表。 -->

### 5.3 结果分析

- **冷请求**　相同输入长度和并发下，两套方案的基线差异为 ____。
- **HBM 命中**　对照平均值、P50 和逐请求记录，主要差异为 ____。
- **DRAM 命中**　在相同实际命中率下，相比 HBM 的额外延迟为 ____。两套方案的输入吞吐差异为 ____。
- **64K 并发 8**　排队与 Prefill 耗时分别为 ____。未达目标命中率、失败或复测的场景为 ____。

**本模型结论**　____

## 6. 综合分析与部署建议

| 分析维度 | 两个模型的共同表现 | 模型间差异及证据 |
|---|---|---|
| 输入从 4K 增至 64K 时的缓存收益 | — | — |
| 并发从 1 提升到 8 时的排队和吞吐变化 | — | — |
| DRAM 相对 HBM 的额外延迟 | — | — |

**部署建议**　____

**适用范围与限制**　____

## 7. 原始数据归档

每组归档保留服务状态、命中检查输出、启动日志、`summary.csv` 和 `requests.jsonl`。LMCache 另存 MP 日志和连接 YAML。若分段复测，注明每个结果目录覆盖的场景。

| 模型 | 缓存方案 | 测试时间段 | 结果目录或链接 | 服务日志及配置 |
|---|---|---|---|---|
| GLM-5.3-Flash | HiCache | — | — | `logs/glm53_hicache_*.log` |
| GLM-5.3-Flash | LMCache | — | — | `logs/glm53_lmcache_*.log`、`logs/lmcache_mp_*.log`、`logs/glm53_lmcache_*.yaml` |
| DeepSeek-V4.1-Flash | HiCache | — | — | — |
| DeepSeek-V4.1-Flash | LMCache | — | — | — |
