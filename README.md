# 单机 8 × H20-3e 部署 GLM-5.3-Flash 与 DeepSeek-V4.1-Flash

两个模型共用一套流程。每次选一个模型和一个缓存后端，在独占节点上运行 18 组测试。四种组合均已在 H20-3e 上跑通。下文 LMCache 示例使用整机共享 **512 GB、Non-Lazy**，脚本默认的 1024 GB 在 DeepSeek 上仍有启动问题。

[启动服务](#start) · [运行压测](#test) · [结果分析](#压测结果分析) · [DeepSeek 参数](#deepseek) · [LMCache 排障](#registration) · [报告模板](BENCHMARK_REPORT.md)

[独立实验 C · LMCache 四个 NUMA 本地池](#numa-c)

## 1. 启动 Docker 容器

准备一台装有 Docker 和 NVIDIA Container Toolkit 的 Linux 主机，将仓库放在 `/home` 或 `/mnt` 下。默认权重目录为 `/home/models/GLM-5.3-Flash` 和 `/home/models/DeepSeek-V4.1-Flash`。在宿主机进入仓库根目录。已有容器可直接进入容器执行第 2 步。

在宿主机运行，脚本会创建并进入 `sglang-h20`，工作目录仍是本仓库。

```bash
bash start_h20_container.sh
```

容器使用 `lmsysorg/sglang:v1.0.0`、特权模式和宿主机网络，允许写入宿主机的 /home、/mnt、/tmp、/root/.cache。仅在可信测试机上运行。后续操作均在同一容器内执行。

## 2. 准备缓存后端

### HiCache 先打补丁

DeepSeek 需要支持滑动窗口的补丁。只装过早期 GLM 补丁时也要升级。

先停止旧服务。下面的脚本为 HiCache 安装或升级仅驱逐 HBM 的接口。看到 `Verified /flush_hbm_cache` 即可继续，重启服务后生效。

```bash
bash patch_hbm.sh
```

补丁增加只驱逐 HBM 的管理接口，保留已有 DRAM 备份。重建容器后需重新安装。[实现与回退说明](hbm/README.md)

### LMCache 首次安装

无需打 HiCache 补丁，已安装的补丁可以保留。同一容器已经安装过 LMCache 0.5.9 时跳到第 3 步。

Docker Hub 超时也可以继续使用当前容器。进入仓库根目录，停止旧推理服务。需要能访问 GitHub 和 Python 包源，容器内有 Git、nvcc、C++ 编译器及可写的 /opt。无需删除旧的 `/opt/sglang100-lmcache059`，无需重新打 HiCache 补丁。

```bash
unset LMCACHE_VENV

# 检查原镜像中的 SGLang、Torch、CUDA 和新环境的包可见性，不安装依赖。
bash setup_lmcache.sh --check

# 使用当前 Torch 和 CUDA 为 H20 编译 LMCache 0.5.9，验证原生扩展、连接器和 CLI。
bash setup_lmcache.sh
```

看到 `Verified imports and CLI flags` 后再启动。安装每个新容器执行一次。默认使用 8 个编译任务，如编译内存紧张可运行 `MAX_JOBS=2 bash setup_lmcache.sh`。重建已安装的扩展可使用 `BUILD_FROM_SOURCE=1 bash setup_lmcache.sh`。安装检查失败时保留首个错误和前面的版本输出，不要在原镜像环境里手动降级 grpcio。

<details>
<summary>编译环境与依赖隔离</summary>

脚本从 `/opt/sglang/bin/python3` 读取实际依赖，参考 [LMCache 官方构建](https://github.com/LMCache/LMCache/blob/v0.5.9/docker/Dockerfile.sglang) 从 Git 标签 v0.5.9 编译。额外依赖写入 `/opt/sglang100-lmcache059-mp`。MP 进程优先加载自己的 grpcio 1.78.0，SGLang 进程通过子目录 client 优先加载原镜像的依赖，两边复用原有 Torch。启动脚本自动选择环境，无需 source activate。回到 HiCache 时直接使用原启动脚本。

</details>

<a id="start"></a>
## 3. 启动服务

**HiCache 直接选下表中的启动命令。LMCache 先启动独立 MP 服务。** 如果已有健康、容量符合要求且无遗留注册占用的 MP，可复用。使用自定义端口时，各终端保持相同的 `LMCACHE_PORT` 和 `LMCACHE_HTTP_PORT`。以下示例避开了本次测试中已被占用的默认管理端口 18080。

```bash
export LMCACHE_HTTP_PORT=18082
LMCACHE_DRAM_GB=512 bash start_lmcache.sh --background --no-l1-use-lazy
bash check_lmcache.sh
```

初始化需要时间。重复执行 `bash check_lmcache.sh`，确认 MP 端口 5556 开放、`healthcheck` 返回 `healthy`、`memory_configured_bytes=512000000000`。Non-Lazy 没有扩容进度。使用 Lazy 时还要等扩容达到 100%。MP 日志在 `logs/lmcache_mp_*.log`。

LMCache MP 默认使用 `numactl --interleave=0,1,2,3`，让新申请的内存页在四个 NUMA 节点间交错分配。首次使用先在容器内运行 `numactl --hardware` 核对节点。缺少命令时可在 Ubuntu 容器安装 `apt-get update && apt-get install -y numactl`。其他拓扑可设置 `LMCACHE_NUMA_NODES=0,1`，复测旧配置可设置 `LMCACHE_NUMA_NODES=off`。修改后需重启 MP，用 `numastat -p 实际MP进程号` 查看实际分布。记录测试时使用的策略，避免混用不同配置的结果。

**每次只启动一个 SGLang 服务。** 若设置过 `MODEL_PATH`，切换模型前请更新它或执行 `unset MODEL_PATH`。

| 模型 | HiCache | LMCache |
|---|---|---|
| GLM-5.3-Flash | `bash start_glm53_hicache.sh --background` | `bash start_glm53_lmcache.sh --background` |
| DeepSeek-V4.1-Flash | `bash start_dsv41_hicache.sh --background` | `LMCACHE_MQ_TIMEOUT=3600 bash start_dsv41_lmcache.sh --background` |

默认地址为 `http://127.0.0.1:10010`。脚本打印日志路径和跟踪命令。等待日志出现 `The server is fired up and ready to roll!`。后台启动返回提示符时，模型可能还在加载。

用 `bash test_benchmark.sh --status` 确认 `health HTTP 200`、模型名和后端。HiCache 对应 `enable_hierarchical_cache True`，LMCache 对应 `enable_lmcache True`。DeepSeek 示例将客户端注册等待从默认 900 秒延长到 3600 秒。检查 SGLang 日志中的 `Effective lmcache.mp.mq_timeout=3600s`。

<a id="test"></a>
## 4. 测性能

SGLang v1.0.0 下，GLM 服务端并发上限为 8，DeepSeek 为 256。客户端均测并发 1 和 8。**下列测试会清空缓存，仅在独占实例上选择对应的一条执行。** 两个模型均采集客户端 TTFT、服务端 TTFT、Prefill 耗时和排队时间，并保留吞吐量与命中率。

| 当前运行的服务 | 完整 Timing 测试（18 组） |
|---|---|
| GLM + HiCache | `bash test_glm53.sh hicache --allow-flush` |
| GLM + LMCache | `bash test_glm53.sh lmcache --allow-flush` |
| DeepSeek + HiCache | `bash test_dsv41.sh hicache --allow-flush` |
| DeepSeek + LMCache | `bash test_dsv41.sh lmcache --allow-flush` |

两条 LMCache 命令仅适用于纯本机 DRAM。两个模型入口都会先检查模型、缓存后端和命中来源，再调用 [test_benchmark_timing.sh](test_benchmark_timing.sh)。

结果按 `results/{glm53,dsv41}/{hicache,lmcache}/时间戳/` 保存。例如 GLM + LMCache 的正式结果在 `results/glm53/lmcache/时间戳/summary.csv`。通用入口按服务返回的模型名和后端自动归档，未知模型沿用 `results/时间戳/`，显式 `--output-dir` 优先。旧版 `run_*.sh` 保留转发功能，历史结果不会移动。

脚本会检查容量和缓存接口，再跑 **18 组**。每组预热 1 批、正式测 **5 批**。并发 1 每组测 5 条，并发 8 每组测 40 条，共 405 条正式请求。打开 `results/模型/后端/时间戳/summary.csv`，按相同输入长度和并发比较 TTFT、吞吐和实际命中率。只有终端显示 `Completed 18/18` 才代表全部跑完。

| 输入 | 输出 | 客户端并发 | 缓存场景 |
|---|---|---|---|
| 4K、32K、64K | 1 token | 1、8 | 未命中、HBM 目标 90%、DRAM 目标 90% |

默认按每组正式请求的总输入量分配命中页。当前 256-token 页配置下，三种输入长度的组目标都能达到 90%。实际比例看 `hbm_ratio` 和 `dram_ratio`。默认样本少，优先比较平均 TTFT、P50 和吞吐，P99 仅供参考。

### 方案一 · 自然挤出 HBM，单测 HiCache DRAM

在独占服务上验证自定义驱逐接口。默认用无关请求挤出 HBM，预埋到目标请求之间不调用任何清理接口。对照模式用 `/flush_hbm_cache`。两者都会在预埋之前、阶段结束后通过 `/flush_cache` 清理两级缓存。原来的 18 组入口保持不变。

1. 如需查看 SGLang 服务日志，按下一节开启 `LOG_CACHE_HITS=1`。已有服务也可直接测试，压测终端会按目标请求输出响应中的同名计数。
2. 先跑一批 4K 并发 1。第二条使用补丁作对照，必须已安装或临时加载驱逐接口。两条命令顺序执行。

```bash
bash test_dram.sh --allow-flush --quick --repeat 1 --no-global-warmup --warmup-batches 0
bash test_dram.sh --allow-flush --quick --repeat 1 --no-global-warmup --warmup-batches 0 --dram-eviction flush
```

3. 确认目标请求只有 host 命中，再按需跑完整 6 组。输入 4096、32768、65536，客户端并发 1、8，输出 1 token。每组预热 1 批、正式 5 批，另有匹配的全局预热。按页对齐后的目标为整组约 90% 的输入命中 DRAM，余下重新计算。单条 4K 快测在 256-token 页下预期 host=3584。

```bash
bash test_dram.sh --allow-flush
bash test_dram.sh --allow-flush --dram-eviction flush
```

自然挤出每批顺序发送 `ceil(GPU token 容量 / 压力请求长度) + 1` 条冷请求，每条最长 65536 tokens。589824 容量下是 10 条，运行时间会显著增加。每批从空缓存开始，独立预埋后再驱逐。压力也可能引发主机淘汰或后台写入，不能保证目标前缀留在 DRAM。任一目标请求发生 HBM、storage 命中或 host 数不符，该组立即停止，不写入汇总，保留失败请求。

两种方式分别输出到 `results/模型/hicache_dram/pressure/时间戳/` 和 `results/模型/hicache_dram/flush/时间戳/`。使用终端打印的实际目录执行 `bash check_dram_hits.sh 结果目录`。按 `rid` 对照服务端 `[CacheHit]` 与客户端 `[DRAM target]`，排除预埋、压力和预热请求。对比 `summary.csv` 的 `ttft_mean_ms`、`input_tok_s`（含命中输入）、`uncached_input_tok_s`（未命中输入）。清理、预埋、驱逐和压力请求不计入正式 TTFT 或吞吐，`evict_s` 单独累计场景内含预热的驱逐耗时。

### 检查 DRAM 请求是否也命中 HBM

已有结果直接执行 `bash check_dram_hits.sh`。默认读取最近一次 GLM + HiCache 的 `requests.jsonl`，也可传入指定结果目录。只检查已写入的正式 DRAM 请求，跳过预热，不代表整轮已完成。纯 DRAM 应满足 `with_hbm=0 mixed=0 invalid=0` 且请求数大于零。每条请求按实际对齐的 `prefix_tokens` 校验。

如需服务端原始计数，停掉旧推理服务后，在第 3 步 HiCache 命令前加 `LOG_CACHE_HITS=1`。例如已装驱逐补丁的 GLM 服务可运行以下命令，保留此前使用的其他环境变量。

```bash
LOG_CACHE_HITS=1 bash start_glm53_hicache.sh --background
tail -F "$(ls -t logs/glm53_hicache_*.log | head -1)" | grep --line-buffered -F '[CacheHit]'
```

另一个终端执行 `bash test_benchmark.sh --check` 或正式压测。TP0 在首个 Prefill 分块计算命中时输出一次 `[CacheHit]`。按 `rid` 对照新版 `requests.jsonl`，服务日志还包含预埋、探针和预热。设备和主机计数均大于零时 `mixed_hbm_dram=True`。若本应走 DRAM 却全部命中 HBM，mixed 也为 False，仍应视为异常。计数反映 SGLang 的前缀归属，不能独立证明实际传输字节数。

同一行还会输出以下 SGLang 原生字段，便于核对匹配与回读是否一致。仅服务端日志包含这四项。

| 字段 | 含义 |
|---|---|
| `req.prefix_len` | 本次可复用的前缀长度 |
| `req.host_hit_length` | 匹配到的主机 FULL KV 前缀长度 |
| `req.host_loaded_length` | 回读后实际纳入设备前缀的 FULL KV 长度 |
| `req.mamba_host_hit_length` | Mamba 状态的主机匹配长度，不能据此判断传输字节数，也不要与 FULL KV 命中数相加 |

日志仅通过临时模块启用，无需重新打补丁。临时驱逐补丁用户保留 `ENABLE_HBM_FLUSH=1`。正式性能对比建议去掉 `LOG_CACHE_HITS` 后重启，避免额外日志开销。

### 停服与切换

核对本次推理日志中的 `SERVER_PID` 和命令，用 `kill -TERM 实际PID` 停止推理，等待进程退出。切换到另一模型的 LMCache 测试前，执行 `bash check_lmcache.sh`，确认上轮缓存已清空、显存回到 MP 空闲水平。切换到 HiCache、更换池容量或结束实验时，确认无其他客户端后执行 `bash stop_lmcache.sh` 释放共享池。启动失败且显存未释放时参见[注册排障](#registration)。

### 对比两种后端

按相同输入长度和并发比较两份 `summary.csv`。先看 Cold，再比较 HBM 和 DRAM。记录实际缓存容量、分配方式和服务端 token 上限。512 GB 共享池与 GLM HiCache 的 8 × 128 GB 预算不同，不能将所有差距归因于后端。

DeepSeek 可使用专用对比工具。GLM 直接对照 `results/glm53/` 下的两份汇总表。

```bash
python3 compare_dsv41.py
```

默认读取 `results/dsv41/{hicache,lmcache}/` 中各自最新的结果目录，缺组或命中不符会报错。也可依次指定两个目录。核对打印的测试路径，输出 `results/dsv41/comparison.csv`。以 HiCache 为基准，TTFT 降幅和输入吞吐增幅为正表示 LMCache 更优。先比较 Cold，再比较 HBM 和 DRAM，结合 Prefill 与排队耗时定位差距。

<a id="numa-c"></a>
## 独立实验 C · LMCache 四个 NUMA 本地池

**实验状态**　已完成本地模拟测试，尚未在 H20 上验证启动、物理页位置和性能。前文跑通的四种组合指基线。实验代码全部位于 [numa_c/](numa_c/)，只在实验 MP 进程内适配 LMCache v0.5.9，退出即失效。原脚本、已安装的包和基线结果都保持原样。

### 为什么做这个实验

512 GB 单池使用 Interleave 时，进程的总内存可以分布均匀，但某张 GPU 回读的 KV 页仍可能在远端节点。我们要测的是在相同总预算下，优先把 KV 分片放在写入 GPU 附近，是否能降低 90% DRAM 命中时的 TTFT。此前 1024 GB Non-Lazy 报过 `cudaHostAlloc failed: 2`，本实验没有验证或解决该问题。

### H20-3e 拓扑与目标分配

以下 GPU、CPU 对应关系来自本机 `nvidia-smi topo -m`，内存容量来自 `numastat -m`。最后两列是实验计划。每个池由两张 GPU 共享，不限制每张卡恰好用 64 GB。

| NUMA | GPU | CPU | 节点内存 GiB | L1 标签 | 目标 GB |
|---|---|---|---:|---|---:|
| 0 | 0、1 | 0–23、96–119 | 503.58 | numa0 | 128 |
| 1 | 2、3 | 24–47、120–143 | 377.98 | numa1 | 128 |
| 2 | 4、5 | 48–71、144–167 | 503.94 | numa2 | 128 |
| 3 | 6、7 | 72–95、168–191 | 503.98 | numa3 | 128 |

单机 TP8、PP1，按 PCI 总线顺序使用 8 张卡。单个 MP 通过四个 [原生 L1 配置](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/v1/distributed/config.py#L1202-L1253) 建立 Non-Lazy 锁页内存池，每池 128000000000 字节，合计 512 GB。沿用 chunk 256、每池 LRU、仅 DRAM。由于 [默认写入策略](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/v1/distributed/storage_controllers/write_policy.py#L99-L113) 只选首池，实验为每个池传入独立 NUMA 映射，按 [KV 分片所属 worker](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/v1/distributed/api.py#L75-L105) 选择目标池。读取和释放沿用 LMCache 的多池归属记录。多卡共享的 KV 只按规范分片键放置一份，其他读卡仍可能跨节点。热点池可能提前淘汰，容量不会自动借给其他池。

### 启动与核验

在已安装 LMCache 0.5.9 的容器内，从仓库根目录执行。先停止旧推理和 MP，确认显存、主机内存和端口已释放。需要 `numastat`、`libnuma.so.1` 和查询自身物理页位置的权限。建议用单独终端，实验使用 5557 和 18083。下列环境变量也要传给后续 SGLang 进程。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID LMCACHE_PORT=5557 LMCACHE_HTTP_PORT=18083
bash numa_c/start.sh --dry-run
bash numa_c/start.sh --background
```

首次可将第二条启动命令改为 `NUMA_POOL_GB=1 bash numa_c/start.sh --background`，用 4 GB 验证分配、权限和 MP 健康。验证后停止小池再启动正式配置。每次启动都会打印独立的结果目录，以下将 `实际目录` 替换为打印的完整路径。

```bash
RUN=实际目录
bash numa_c/check.sh "$RUN"
```

检查 `mp.log` 的四条 `POOL`。每池均匀抽查 256 个地址，全部落在目标节点才通过。抽样权限不足、位置不符或 GPU 拓扑不符时停止启动。出现 `NUMA_C_READY` 后还要等待检查脚本显示 `Healthy MP, four pools`。正式配置下四个池的 configured 均应为 128000000000。不要用基线的 MP 检查或停服脚本管理本实验。

保持模型和负载不变，复用已验证的 SGLang 服务与计时客户端作为对照工具。以下以 DeepSeek 为例。等待推理服务就绪后再执行测试。GLM 使用 `bash start_glm53_lmcache.sh --background` 并将输出路径末尾换为 `glm53`。

```bash
LMCACHE_MQ_TIMEOUT=3600 bash start_dsv41_lmcache.sh --background
```

```bash
bash test_benchmark.sh --status
bash test_benchmark.sh --check
bash numa_c/check.sh "$RUN"
bash test_benchmark_timing.sh --allow-flush --lmcache-dram-only --output-dir "$RUN/dsv41"
bash numa_c/check.sh "$RUN"
```

确认模型、后端和命中探针正确后再跑正式 18 组。若命中来源或数量异常，保留日志并判定该组无效。结束时先停 SGLang，核对 `cat "$RUN/pid"` 对应的命令确为本次 `numa_c/mp.py`，再向该 PID 发送 SIGTERM。关闭实验终端即可恢复原有端口环境。

### 实测记录

每次检查在 `$RUN/check_*/` 保存进程 NUMA 分布、路由日志、健康和状态 JSON。启动目录另存拓扑、启动前内存和提交号。`FIRST_ROUTE` 仅说明已选择目标池，需结合探针后的 used、objects 和真实命中验证。完整测试后复查四池 used 和 objects 是否归零。RSS 保留不能作为清理失败的依据。

| 运行目录 / 模型 | 池 | 本地抽样页 / 256 | 首次路由 worker | 探针后 used / objects | 清理后 used / objects |
|---|---|---|---|---|---|
| 待测 | numa0 | — | — | — | — |
| 待测 | numa1 | — | — | — | — |
| 待测 | numa2 | — | — | — | — |
| 待测 | numa3 | — | — | — | — |

对照组使用 512 GB 单池 Non-Lazy + Interleave。两组保持模型、TP、token 上限、预热和连接策略一致，分别记录 Cold、HBM、DRAM 的结果。四池同时改变了淘汰范围和分配路径，单凭 TTFT 差异无法证明跨 NUMA 传输是唯一原因。

| 模型 / 输入 / 并发 / 命中来源 | 配置 | 实测命中率 | 客户端 TTFT 均值 / P50 ms | 服务端 TTFT / Prefill / 排队均值 ms | 输入 tok/s | 结果目录 |
|---|---|---|---|---|---|---|
| 待测 | 单池 Interleave | — | — | — | — | — |
| 待测 | 四池本地分配 | — | — | — | — | — |

## 压测选项与计时

### 全局预热（默认开启）

每次启动压测先执行一次全局预热。正常运行第 4 步的命令即可，无需手动多跑一轮。完整矩阵包含以下预热步骤，按表中顺序执行。

| 输入 | 并发 | 缓存来源 | 每个组合的批次 |
|---|---|---|---:|
| 4096 | 1、8 | Cold | 1 |
| 32768 | 1、8 | Cold | 1 |
| 4096 | 1 | HBM、DRAM，目标 90% | 2 |

共 6 组、8 批、22 条请求，另有预埋。页大小为 256 时，两批命中各覆盖一次剩余 256 和 512 token 的 Prefill。全局预热使用独立输入，各组结束后调用缓存清理接口。命中校验或清理失败会停止运行。正式阶段仍按场景预热 1 批、测量 5 批，合计 405 条正式请求。

全局预热单独写入 `global_warmup.jsonl`，不计入正式 TTFT、吞吐和 `measured_s`。查看 `config.json` 的 `global_warmup_plan` 可核对实际计划。筛选场景时只执行与表中匹配的组合，单测 64K 等无匹配场景会跳过全局预热。

如需和旧版对照，在压测命令末尾加 `--no-global-warmup`。通用入口的 `--warmup-batches 0` 仅关闭场景预热。比较预热效果时，两种条件分别从新启动的推理服务开始。

### HTTP 连接设置

HiCache 和 LMCache 压测默认关闭 HTTP Keep-Alive，每个请求新建连接。原有命令无需修改。DeepSeek + LMCache 在 32K 输入、并发 8 的 Cold 测试中曾在第二批断连，关闭连接复用后两批均完成。客户端遇到断连仍会停止，不自动重试生成请求，以免改变命中率。

启动时检查 `HTTP Keep-Alive: disabled`。结果目录的 `config.json` 会记录 `"keep_alive": false`。新建 TCP 连接的时间计入客户端 TTFT 和吞吐计时，服务端指标仍取自 SGLang。比较两种缓存后端时请使用相同的连接设置。

仅在复现旧版行为时，把 `--keep-alive` 加在压测命令末尾。以下两条命令任选其一。

```bash
# DeepSeek + LMCache 全量对照，允许连接复用
bash test_dsv41.sh lmcache --allow-flush --keep-alive

# 仅复测纯 DRAM LMCache 的 32K、并发 8、Cold 两批，默认每次新建连接
bash test_benchmark_timing.sh --allow-flush --lmcache-dram-only \
    --input-len 32768 --concurrency 8 --cache-source cold --repeat 2 --warmup-batches 0
```

### 自定义测试

以下用 HiCache 举例。需要服务端计时时将 `test_benchmark.sh` 换成 `test_benchmark_timing.sh`。纯 DRAM 的 LMCache 压测需额外加 `--lmcache-dram-only`，例如 `bash test_benchmark_timing.sh --allow-flush --quick --lmcache-dram-only`。

| 可选测试 | 命令 |
|---|---|
| 只测冷请求 | `bash test_benchmark.sh --allow-flush --cache-source cold` |
| 只测 HBM | `bash test_benchmark.sh --allow-flush --cache-source hbm` |
| 只测 DRAM，自动预埋 | `bash test_benchmark.sh --allow-flush --cache-source dram` |
| 每组重复 10 批 | `bash test_benchmark.sh --allow-flush --repeat 10` |
| 每组固定 104 条正式请求 | `bash test_benchmark.sh --allow-flush --num-prompts 104` |

`--repeat` 和 `--num-prompts` 二选一。所有模式都维持客户端分批并发，等本批全部返回后再发下一批。

**仅限纯主机内存配置使用 `--lmcache-dram-only`**。SGLang 可能将独立进程回读计入 `storage`。此参数确认没有磁盘、远端等其他存储，允许将回读归入 `dram_ratio`。原始计数保存在 `requests.jsonl` 的 `raw_host` 和 `raw_storage`，汇总表用 `backend` 区分后端。命中来源或数量不符合预期时停止测试。探针显示原始计数。

<details>
<summary>GLM + HiCache 基线检查与故障排查</summary>

| 需求 | 命令或处理方式 |
|---|---|
| 查看服务参数、最新日志的 TP0 缓存分配和服务 PID | `bash test_benchmark.sh --status` |
| 仅验证 HBM 和 DRAM 回读，会驱逐 HBM | `bash test_benchmark.sh --check` |
| 快速试跑 4K、并发 1 的三种场景 | `bash test_benchmark.sh --allow-flush --quick` |
| 指定其他权重路径 | 在启动命令末尾加上模型目录 |
| 预览启动参数 | `DRY_RUN=1 bash start_glm53_hicache.sh` |
| 停止服务 | 核对最新日志中的 SERVER_PID 和进程命令后，向该 PID 发送 SIGTERM。不要误停启动脚本。 |
| 检查或回退补丁 | `bash patch_hbm.sh check` 或停服后执行 `bash patch_hbm.sh revert` |

启动脚本会尝试将当前进程的 memlock 提高至 unlimited，检查权重、版本、GPU 数和 cgroup 内存上限。命令行路径优先于 MODEL_PATH，默认路径为 /home/models/GLM-5.3-Flash。每次启动单独写入 `logs/`，文件名含容器时间和进程号。高吞吐脚本还会在文件名中标注配置、Prefill 后端和图模式。

原始基线脚本在日志末尾记录 EXIT 行，包含退出阶段、退出码和启动脚本收到的信号。高吞吐脚本直接启动服务，不追加 EXIT 行。停止后台服务前先核对日志中的 SERVER_PID。前台 Ctrl+C 通常对应 SIGINT。

| 接口 | 如何判断 |
| --- | --- |
| `/health` | 应显示 `health HTTP 200`。SGLang v1.0.0 成功时响应正文为空，省去 `-w` 时可能看不到任何输出。 |
| `/v1/models` | 检查 `data[0].id` 为 `GLM-5.3-Flash`，本配置的 `max_model_len` 为 69632。 |
| `/generate` | 检查 `meta_info.completion_tokens` 为 1。一次实测中输入为 3 tokens，输出“首都”对应 1 token。具体文字可变。 |

短请求返回 `cached_tokens: 0` 和 `cached_tokens_details: null` 属于正常情况。没有命中时 SGLang 不提供分层计数，无法据此判断 HiCache 是否启用。用 `--check` 验证长前缀。首次请求的延迟不作为稳态压测结果。验证期间保持服务运行，Ctrl+C 会停止前台服务。

</details>

## 模型启动参数

依赖采用 [SGLang v1.0.0 的 MP 接口](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/storage/lmcache/README.md) 和 [LMCache v0.5.9 适配器](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/integration/sglang/unified_kv_adapter.py)。仅查看启动参数可运行 `bash start_glm53_lmcache.sh --dry-run`。

### GLM-5.3-Flash 基线

如需比较 TileLang、Q8 和 Breakable CUDA Graph，参见[高吞吐方案对照](#高吞吐方案对照)。

| 对照项 | HiCache 原始基线 | LMCache |
|---|---|---|
| 相同参数 | TP8、TileLang、上下文 69632、总 token 589824、并发上限 8、分块预填充 4096、静态显存比例 0.80、关闭两种 CUDA Graph | 同左 |
| 后端 | `--enable-hierarchical-cache` | `--enable-lmcache --lmcache-config-file`，独立 MP 进程 |
| 主机缓存 | 每个 TP rank 128 GB | 脚本默认全机共享 1024 GB，`--l1-size-gb 953.67431640625` 按 GiB 换算，按需分配，LRU，chunk 256。使用默认容量时两者预算相同，实际驻留和可缓存 token 数可能不同 |
| DRAM 回读前 | 调用补丁接口 `/flush_hbm_cache`，保留主机备份 | 调用 `/flush_cache` 清理 SGLang 本地缓存，保留独立 MP 的数据 |

<a id="deepseek"></a>
### DeepSeek-V4.1-Flash

默认目录为 `/home/models/DeepSeek-V4.1-Flash`。若不同，先设置 `export MODEL_PATH=/实际权重目录`。检查 [官方权重配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) 中的 `deepseek_v41`，使用 [SGLang 的 dsv4 后端](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx)。两套推理脚本使用 [SGLang v1.0.0 的 H200 单机 Flash 高吞吐配置](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx#L246-L264)作为起点。保留当前镜像、模型路径、服务名、本机地址和指标采集。LMCache MP 为本仓对照实验，官方 H200 配方没有验证这一组合。

| 对照项 | HiCache | LMCache |
|---|---|---|
| 并行与容量 | TP8 + EP8，dsv4，flashinfer_mxfp4 | 同左 |
| 调度 | 服务端上限 256，客户端并发 1 / 8，静态显存比例 0.80 | 同左 |
| CUDA Graph | Decode 捕获上限 64，Prefill 由引擎决定 | 同左 |
| 上下文 / Prefill 分块 | 由 SGLang 根据模型和设备确定 | 同左 |
| `--max-total-tokens` | 自动 | 589824 |
| LMCache 客户端操作超时 | 不适用 | 默认 900 秒，示例 3600 秒，含 KV 注册 |
| 推理与工具调用解析器 | auto / auto | 同左 |
| 主机缓存 | `--hicache-ratio 2`，write_through，kernel，page_first | 独立 MP 默认共享 1024 GB，chunk 256，LRU，仅本机 DRAM |

TP8 下使用 EP8，避免将专家中间维度 2304 切成 288 而触发 MXFP4 的 128 对齐错误。SGLang v1.0.0 的 DeepSeek V4 主机池按页数比例分配。可用 `DSV41_HICACHE_RATIO` 调整比例，默认 2 不保证每 rank 128 GB。正式比较前请记录实际 DRAM 分配量。

### H20-3e 实机核对

- 先用 `DRY_RUN=1 bash start_dsv41_hicache.sh` 或 `bash start_dsv41_lmcache.sh --dry-run` 查看实际命令。GLM 的 `MAX_RUNNING_REQUESTS` 和 `MAX_TOTAL_TOKENS` 不覆盖 DeepSeek 配方。
- 观察 MXFP4 初始化、显存分配与 CUDA Graph 捕获。若报错，保留第一段异常和启动命令，两套脚本均不会自动降配。
- 服务就绪后执行 `bash test_benchmark.sh --status`。核对 TP8、EP8、服务端并发上限和实际 token 容量。按现有脚本检查条件，64K × 8 需要 `max_req_input_len > 65536` 且 `max_total_num_tokens >= 524296`。不足时先讨论参数调整，避免将缺组结果用于完整对比。256 是服务端允许的请求数上限，不保证 256 条长输入同时驻留。

<a id="registration"></a>
## LMCache 初始化与注册排障

| 阶段 | 现象 | 处理 |
|---|---|---|
| MP 启动 | 管理端口被占用或健康检查返回 404 | 核对进程和端口，使用第 3 步的 18082 示例。 |
| MP 分配主机内存 | 1024 GB Non-Lazy 曾报 `cudaHostAlloc failed: 2` | 检查进程 memlock、主机可用内存和容器限制。先用 512 GB 验证。此时尚未进入 SGLang 注册阶段。 |
| SGLang 注册 KV | 1024 GB Lazy 曾在部分 GPU 注册后超时 | 对照两边日志。第 3 步保留 CUDA Graph 并延长客户端超时，延长等待不会加速注册。 |

### 核对 DeepSeek 超时参数

以下展示脚本默认值。使用第 3 步的命令时，日志和 YAML 中的 900 应变为 3600。

在容器中运行 `bash start_dsv41_lmcache.sh --dry-run` 可预览参数和 `Requested lmcache.mp.mq_timeout=900s`。预览不会创建 YAML。

正式启动时，先等待独立 MP 就绪和内存扩容完成，再运行 `bash start_dsv41_lmcache.sh --background`。按终端打印的 `Log:` 路径查看本次 **SGLang 推理日志**，开头应有 `Effective lmcache.mp.mq_timeout=900s`。同名 YAML 应包含以下配置。

```yaml
extra_config:
  lmcache.mp.mq_timeout: 900
```

如果只有 `mp_host` 和 `mp_port`，先核对本轮日志路径以及 [DeepSeek 启动脚本](start_dsv41_lmcache.sh) 和 [公共启动工具](common/server_utils.sh) 的版本。端口监听检查的等待上限仍为 300 秒。

### 清理与重试

1. 在启动 MP 的同一容器和仓库目录执行 `bash check_lmcache.sh`。自定义过 `LOG_PATH`、`LMCACHE_VENV` 或端口时沿用原环境。检查结果是当前快照。注册 ID 和 CUDA 设备来自这次 MP 日志的累计记录，不能证明所有客户端收到响应。缓存对象为零时仍可能有显存占用。
2. 确认 SGLang 已退出且没有其他客户端使用该 MP，再执行 `bash stop_lmcache.sh`。脚本核对本容器的命令、端口和日志 PID，发送 TERM 并等待 30 秒，随后打印资源状态。仅在确认仍未退出且可以丢弃缓存时运行 `bash stop_lmcache.sh --force`，它会再次等待 30 秒才发送 KILL。不要拿 nvidia-smi 显示的宿主机 PID 在容器内直接操作。
3. 旧进程退出且显存恢复后，优先回到第 3 步。若要复现不同容量下的行为，改选下表一条命令启动 MP，再按第 3 步检查就绪状态。

   | 整机共享池 | 启动命令 | `memory_configured_bytes` |
   |---|---|---:|
   | 128 GB 诊断 | `LMCACHE_DRAM_GB=128 bash start_lmcache.sh --background` | 128000000000 |
   | 1024 GB 默认 | `bash start_lmcache.sh --background` | 1024000000000 |
   | 1024 GB Non-Lazy 对照 | `LMCACHE_DRAM_GB=1024 bash start_lmcache.sh --background --no-l1-use-lazy` | 1024000000000 |

4. 仅在单独排查 CUDA Graph 时，用以下命令替换 DeepSeek + LMCache 启动命令。对照两次启动应使用相同的 `LMCACHE_MQ_TIMEOUT`。

```bash
bash start_dsv41_lmcache.sh --diagnose --background
```

诊断模式关闭 Prefill 和 Decode CUDA Graph，移除 Decode 捕获批量上限，保留 589824 token、默认 900 秒和 JIT 设置。按输出的路径查看 SGLang 日志，同时用 `bash check_lmcache.sh` 观察 MP。记录两边的注册时间、首个异常或服务就绪时间。单次成功不能排除 JIT 或其他因素。正式对比时恢复默认启动命令，诊断结果单独保存。

## 高吞吐方案对照

本节仅适用于 GLM-5.3-Flash。

第 3 步使用的 [原始基线脚本](start_glm53_hicache.sh) 用于复现已有测试。下面的 [高吞吐脚本](start_glm53_high_throughput.sh) 参考 [SGLang v1.0.0 的 H200 高吞吐配置](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx#L1331-L1352)。**在 H20 上建议先跑 A，再跑 B**。四种方案已做命令预览，尚未在 H20 上完成性能验证。

### 每轮选择一条启动命令

| 方案 | 启动命令 | `--dsa-prefill-backend` | `--cuda-graph-backend-prefill` |
|---|---|---|---|
| A · TileLang | `bash start_glm53_high_throughput.sh --background` | `tilelang` | 自动 |
| B · Q8 | `bash start_glm53_high_throughput.sh --background --q8` | `flashmla_sparse_q8` | 自动 |
| C · TileLang + BCG | `bash start_glm53_high_throughput.sh --background --bcg` | `tilelang` | `breakable` |
| D · Q8 + BCG | `bash start_glm53_high_throughput.sh --background --q8 --bcg` | `flashmla_sparse_q8` | `breakable` |

- **Q8** 只改变稀疏 Prefill 的计算路径。B 和 D 要求 SM90 及支持该算子的 SGLang 构建。四组都用 BF16 存储 KV，Decode 都用 TileLang。[Q8 实现说明](https://github.com/sgl-project/sglang/pull/41790)
- **BCG** 指 Breakable CUDA Graph。`--bcg` 只指定 Prefill 图后端。表中“自动”表示脚本未传该参数，实际选择由 SGLang 决定。结合启动日志和目标批次的 `cuda graph` 字段确认是否执行了图。

### 原始基线、A–D 与 Cookbook 的参数差异

| SGLang 参数 | 原始基线 | H20 方案 A–D | 加 `--cookbook` 后 |
|---|---|---|---|
| `--tp-size` / `--ep-size` | 8 / 自动 | 8 / 8 | 8 / 8 |
| `--moe-runner-backend` | 自动 | `deep_gemm` | `deep_gemm` |
| `--mamba-full-memory-ratio` | 自动 | 0.9 | 0.9 |
| `--kv-cache-dtype` | 自动，实测 BF16 | `bfloat16` | `bfloat16` |
| DSA Prefill / Decode | TileLang / TileLang | 按上表 / TileLang | 按上表 / TileLang |
| CUDA Graph Prefill / Decode | 两阶段显式关闭 | 按上表 / 自动 | 按上表 / 自动 |
| `--enable-hierarchical-cache` / `--hicache-size` | 开启 / 128 GB 每卡 | 开启 / 128 GB 每卡 | 开启 / 32 GB 每卡 |
| `--hicache-write-policy` / `--hicache-io-backend` / `--hicache-mem-layout` | `write_through` / `kernel` / `page_first` | 同原始基线 | 自动 |
| `--context-length` / `--max-total-tokens` | 69632 / 589824 | 69632 / 589824 | 自动 |
| `--max-running-requests` / `--chunked-prefill-size` | 8 / 4096 | 8 / 4096 | 自动 |
| `--mem-fraction-static` | 0.80 | 0.80 | 自动 |
| `--enable-metrics` | 开启 | 开启 | 未指定 |
| `--served-model-name` | `GLM-5.3-Flash` | `GLM-5.3-Flash` | 未指定 |
| `--trust-remote-code` | 开启 | 未指定 | 未指定 |

`--cookbook` 可叠加到 A–D 任一命令。例如 `bash start_glm53_high_throughput.sh --background --cookbook --q8 --bcg` 对应 H200 高吞吐模板的 Q8、BCG、L1 + L2 组合。切换后先用 `bash test_benchmark.sh --status` 核对实际容量、并发和写策略。自动配置未必满足 8 条独立 64K 输入的预算。给高吞吐启动命令加 `--dry-run` 可只打印完整参数。

### 如何比较结果

1. 每次切换方案前先停止上一轮服务。保持模型权重、镜像、输入长度、并发、请求数和随机种子一致。
2. 服务就绪后执行第 4 步。建议按方案分目录保存，例如 A 用 `bash test_benchmark.sh --allow-flush --output-dir results/A`，其他轮替换目录名。每轮保留对应的启动日志，四轮共 72 组。
3. 在各自的 `summary.csv` 中按 `input_len`、`concurrency` 和 `source` 匹配行，先核对 `hbm_ratio`、`dram_ratio`，再对比 `ttft_mean_ms`、`ttft_p50_ms`、`req_s` 和 `input_tok_s`。
4. **A 对 B、C 对 D** 比较 Q8 的影响。**A 对 C、B 对 D** 比较显式启用 BCG 与自动策略的差异。原始基线与 A 同时改变了 EP、MoE、Mamba 和图策略，只适合比较整套配置。

## 压测结果分析

8 条无共享前缀的 64K 输入合计 524,288 tokens。按每条再留 1 个输出位置估算为 524,296 tokens。GLM 基线启动脚本默认将 GPU 池上限设为 589,824，给页对齐和调度留余量。实机已确认服务端报告并发上限 8、GPU 池 589,824 tokens、页大小和 Mamba 跟踪间隔均为 256。DeepSeek + HiCache 自动确定 GPU 池大小。启动后用 `/server_info` 检查实际容量，并重新核对主机池分配。下方历史实测容量仅对应原配置。

并发 8 不保证单次前向计算恰好有 8 条请求。SGLang 会动态调度，GLM 基线长输入按 4,096 token 分块预填充。输出只有 1 token 时尤其要区分客户端并发与实际批大小。若要对比服务端限流，分别设置 `MAX_RUNNING_REQUESTS=1` 和 `8` 并重启，保持客户端负载和 token 上限一致。

`--check` 的复用请求包含 4,096 个共享 token 和 256 个新 token，完整复用时命中率为 94.12%。该脚本用于检查命中来源，不统计 90% 命中场景的性能。

### 前缀复用与三阶段测试

每个输入长度、并发组合按 Cold → HBM → DRAM 运行。Cold 每条要求零命中，HBM 要求命中全部来自设备，DRAM 每批回读前只清设备缓存。每个阶段也可单独运行。所有预热和正式请求均检查命中来源和数量，失败组不写入汇总。清空缓存不释放预分配内存池。

### 按 GPU 容量选择预埋方式

脚本读取 `/server_info` 的 `max_total_num_tokens` 和页大小。HBM 共享预埋预算包括所有独立前缀、预热及正式请求的独立后缀（按页对齐），另给每个并发请求预留一页。它是保守估算，未覆盖 Mamba 状态槽位等独立资源，仍逐请求核对实际命中来源。

- `shared` 表示一次预埋、多批复用。只有共享预埋的 HBM 阶段才会把完整备份留给紧接的同配置 DRAM 阶段。
- `per_batch` 表示预算超过容量。每批（含预热）开始前清空两层并只预埋本批所需前缀。按整组分配的页数不变。DRAM 阶段会重新预埋完整前缀集，若仅预埋这些前缀也放不下，DRAM 同样按批预埋。
- `none` 表示冷请求，无需预埋。每个阶段结束后清理缓存，除非下一阶段复用完整备份。末组和测量异常时也尝试清理。仅用于独占服务，LMCache 会额外调用 `/hicache/storage-backend/clear` 清空共享 MP 缓存，接口确认不代表已独立核实每条数据均已删除。

以 65536 输入、并发 8、页大小 256、预热 1 批和正式 5 批为例，共享预算为 847616 tokens，超过 589824。此时 HBM 预埋 6 × 8 条，正式统计仍是 40 条，组目标 90%。其他默认 HBM 组合仍使用共享预埋。重新预埋会增加整轮耗时。汇总中的 `priming_strategy`、`shared_budget_tokens`、`primed_groups` 分别记录策略、共享预算和实际预埋请求数。`prime_s`、`batch_reset_s`、`evict_s` 分别统计预埋、同阶段批间重置和 DRAM 回读前设备驱逐耗时，均不计入 `measured_s`。

复测 64K 并发 8 的两种命中场景，保留默认预热和 5 批正式请求。LMCache 纯内存配置另加 `--lmcache-dram-only`。

```bash
bash test_benchmark_timing.sh --allow-flush --input-len 65536 --concurrency 8 --cache-source hbm dram
```

### 为什么每条请求的前缀长度会不同

先将本组正式请求的目标命中总量就近取整到完整页，再沿请求顺序均匀分配。预热批不参与分配比例统计。以下为默认 5 批、页大小 256 的计划。每个长度都有独立前缀，避免依赖长前缀的中间 Mamba 检查点。

| 输入 tokens | 短 / 长前缀 tokens | 并发 1 短 / 长条数 | 并发 8 短 / 长条数 | 组计划命中率 |
|---:|---:|---:|---:|---:|
| 4096 | 3584 / 3840 | 3 / 2 | 24 / 16 | 90% |
| 32768 | 29440 / 29696 | 4 / 1 | 32 / 8 | 90% |
| 65536 | 58880 / 59136 | 3 / 2 | 24 / 16 | 90% |

指定 `--num-prompts` 时允许最后一批不足并发上限，记录在 `last_batch`。此时按页取整后不一定正好 90%，例如 4K、104 条为 90.024%。指定 `--hit-ratio` 时 0 生成 Cold 组，正比例用于选中的 HBM 和 DRAM 阶段。

### 如何读结果

新版 `test_benchmark_timing.sh` 在同一批请求上增加下列指标，沿用原版的缓存控制和逐请求校验。统计公式参考 [SGLang v1.0.0 serving benchmark](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/benchmark/serving.py)，由本仓库的 Python + aiohttp 脚本执行。分批计时排除了驱逐和预埋，不能直接与官方连续发压的整轮吞吐比较。

| requests.jsonl 字段 | 来源及含义 |
|---|---|
| `client_ttft_ms` | 等同原有 `ttft_ms`，客户端发起请求到首个输出 token |
| `server_ttft_ms` | SGLang `meta_info.first_token_latency`，服务端接收请求到首 token |
| `prefill_latency_ms` | `meta_info.prefill_latency`，进入前向计算到 Prefill 完成的时间，不能单独代表缓存回读耗时 |
| `queue_time_ms` | `meta_info.queue_time`，服务端记录的排队时间 |

服务端字段从秒换算为毫秒。汇总表按正式请求给出有效样本数、均值、总体标准差和 P50/P90/P95/P99，例如 `server_ttft_count`、`server_ttft_mean_ms`、`server_ttft_p95_ms`。先核对各项 `*_count` 与 `requests` 是否一致。缺失值记为 null，统计时跳过，全缺失时 CSV 留空并告警。若无服务端数据，检查启动参数 `--enable-metrics` 及 [SGLang 计时字段](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/observability/req_time_stats.py)。新增 `total_tok_s` 为每秒输入与输出 token 数之和。

每次运行写入独立的 `results/模型/后端/时间戳/`。config.json 记录配置，requests.jsonl 包含逐请求计数和 TTFT，summary.csv 与 summary.json 每完成一组就更新。比例列取值为 0 到 1。

- `requests.jsonl` 的 `prefix_tokens` 是单条计划命中长度，`prefix_group` 标识组内复用的前缀。汇总的 `prefix_tokens` 是平均值，`prefix_min` 和 `prefix_max` 是范围，`planned_ratio` 为按页对齐的组目标。
- `primed_groups` 为本阶段新写入的前缀数，`reused_hbm_plan` 表示是否沿用上个 HBM 阶段的预埋。`prime_s` 为写入请求耗时，`evict_s` 为本阶段 HBM 驱逐和重试耗时。两者均不计入 `measured_s`。终端最后显示整轮墙钟时间。
- TTFT 从客户端开始发送已序列化的请求到收到首个含输出 token 的 /generate 流事件，包含网络与排队。汇总 Mean、P50、P90、P99，单位毫秒。
- 每批同时发出 C 条请求，等全部流结束再准备下一批。客户端并发与服务端实际调度批大小可能不同。吞吐分母为各正式批次耗时之和，排除构造、预热、重置和驱逐。此指标反映分批请求的吞吐。
- req_s 为请求每秒，input_tok_s 包含命中部分，uncached_input_tok_s 只计未命中输入。每请求输出 1 token，output_tok_s 与 req_s 相等。

## GLM 实机启动记录与缓存容量

以下记录来自原配置（并发上限 4，GPU token 池 294,912）。新默认配置的分配量请用 `bash test_benchmark.sh --status` 复核。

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

## GLM 原始基线默认配置与排查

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
