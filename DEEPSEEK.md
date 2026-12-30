# DeepSeek-V4.1-Flash 缓存对比

在已有 SGLang 1.0.0 容器内进入仓库根目录。先停止 GLM 推理和旧 MP，确认 GPU、主机内存及端口已释放。测试会清理实例缓存，仅用于独占节点。已安装 LMCache 0.5.9 时无需重复安装，否则先按 [README](README.md) 完成安装。

默认目录为 `/home/models/DeepSeek-V4.1-Flash`。若不同，先设置 `export MODEL_PATH=/实际权重目录`。检查 [官方权重配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) 中的 `deepseek_v41`，使用 [SGLang 的 dsv4 后端](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx)。两套推理脚本使用 [SGLang v1.0.0 的 H200 单机 Flash 高吞吐配置](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx#L246-L264)，待 H20-3e 实测。保留当前镜像、模型路径、服务名、本机地址和指标采集。LMCache MP 为本仓对照实验，官方 H200 配方没有验证这一组合。

| 对照项 | HiCache | LMCache |
|---|---|---|
| 并行与容量 | TP8 + EP8，dsv4，flashinfer_mxfp4 | 同左 |
| 调度 | 服务端上限 256，客户端并发 1 / 8，静态显存比例 0.80 | 同左 |
| CUDA Graph | Decode 捕获上限 64，Prefill 由引擎决定 | 同左 |
| 上下文 / Prefill 分块 | 由 SGLang 根据模型和设备确定 | 同左 |
| `--max-total-tokens` | 自动 | 589824 |
| LMCache 客户端操作超时 | 不适用 | 900 秒，含 KV 注册 |
| 推理与工具调用解析器 | auto / auto | 同左 |
| 主机缓存 | `--hicache-ratio 2`，write_through，kernel，page_first | 独立 MP 共享 1024 GB，chunk 256，LRU，仅本机 DRAM |

TP8 下使用 EP8，避免将专家中间维度 2304 切成 288 而触发 MXFP4 的 128 对齐错误。SGLang v1.0.0 的 DeepSeek V4 主机池按页数比例分配。可用 `DSV41_HICACHE_RATIO` 调整比例，默认 2 不保证每 rank 128 GB。正式比较前请记录实际 DRAM 分配量。

### H20-3e 实机核对

- 先用 `DRY_RUN=1 bash start_dsv41_hicache.sh` 或 `bash start_dsv41_lmcache.sh --dry-run` 查看实际命令。GLM 的 `MAX_RUNNING_REQUESTS` 和 `MAX_TOTAL_TOKENS` 不覆盖 DeepSeek 配方。
- 观察 MXFP4 初始化、显存分配与 CUDA Graph 捕获。若报错，保留第一段异常和启动命令，两套脚本均不会自动降配。
- 服务就绪后执行 `bash run_benchmark.sh --status`。核对 TP8、EP8、服务端并发上限和实际 token 容量。按现有脚本检查条件，64K × 8 需要 `max_req_input_len > 65536` 且 `max_total_num_tokens >= 524296`。不足时先讨论参数调整，避免将缺组结果用于完整对比。256 是服务端允许的请求数上限，不保证 256 条长输入同时驻留。

## 1. HiCache

停服后安装或升级滑动窗口驱逐补丁。之前装过 GLM 版也需要执行。

```bash
bash patch_hbm.sh
bash start_dsv41_hicache.sh --background
```

在 `logs/dsv41_hicache_*.log` 确认推理服务就绪，再检查命中并跑 18 组。

```bash
bash run_dsv41.sh hicache --allow-flush
```

完成后对本次日志中的 SERVER_PID 执行 `kill -TERM`，等待推理进程退出，确认显存和主机内存释放。

## 2. LMCache

本轮为 H20-3e 注册超时排查，同时调整了总 token 上限与客户端超时。成功启动后仍需核对两种后端的实际 `max_total_num_tokens` 和预埋策略，不能把性能变化单独归因于缓存后端。

先用 `nvidia-smi` 确认上次失败的 GPU 占用已释放。启动独立 MP 后，等待 `logs/lmcache_mp_*.log` 中的内存扩容达到 100%，再执行第二条命令。已有健康且扩容完成的 MP 可跳过第一条。

```bash
bash start_lmcache.sh --background
# 确认 MP 就绪且已完成内存扩容后再执行
bash start_dsv41_lmcache.sh --background
```

在 `logs/dsv41_lmcache_*.log` 中确认 `Effective lmcache.mp.mq_timeout=900s`。脚本用 LMCache 的配置加载器回读同名 YAML，若环境变量 `LMCACHE_EXTRA_CONFIG` 覆盖超时则停止启动。该值不改变脚本等待 MP 端口监听的 300 秒上限。推理服务就绪后再执行以下测试。脚本使用 `--lmcache-dram-only`，禁止在配置了磁盘或远端存储时使用。

```bash
bash run_dsv41.sh lmcache --allow-flush
```

测完先停止 SERVER_PID，待退出后按需运行 `bash stop_lmcache.sh`。

<a id="registration"></a>
### 注册超时后如何重试

**优先保留原 CUDA Graph 配置并延长等待时间**。按下方第 1～3 步清理失败现场并启动默认 1024 GB 的 MP，随后用下面的命令替代第 4 步。不要加 `--diagnose`。Decode 捕获上限为 64，Prefill 由引擎决定，总 token 上限仍为 589824。

```bash
LMCACHE_MQ_TIMEOUT=3600 bash start_dsv41_lmcache.sh --background
```

检查本次 SGLang 日志中的 `Effective lmcache.mp.mq_timeout=3600s`。该变量只影响 DeepSeek 的 LMCache 客户端操作等待时间，默认 900 秒。延长等待不会加速注册。若需单独排查 CUDA Graph，再使用第 4 步。

1. 在启动 MP 的同一容器和仓库目录执行 `bash check_lmcache.sh`。自定义过 `LOG_PATH`、`LMCACHE_VENV` 或端口时沿用原环境。检查结果是当前快照。注册 ID 和 CUDA 设备来自这次 MP 日志的累计记录，不能证明所有客户端收到响应。缓存对象为零时仍可能有显存占用。
2. 确认 SGLang 已退出且没有其他客户端使用该 MP，再执行 `bash stop_lmcache.sh`。脚本核对本容器的命令、端口和日志 PID，发送 TERM 并等待 30 秒，随后打印资源状态。仅在确认仍未退出且可以丢弃缓存时运行 `bash stop_lmcache.sh --force`，它会再次等待 30 秒才发送 KILL。不要拿 nvidia-smi 显示的宿主机 PID 在容器内直接操作。
3. 确认旧进程消失、显存回到启动前水平后，选择下表中的一条命令。重复执行 `bash check_lmcache.sh`，核对配置字节数，等到健康检查为 healthy、MP 端口开放且内存扩容达到 100%。

   | 整机共享池 | 启动命令 | `memory_configured_bytes` |
   |---|---|---:|
   | 128 GB 诊断 | `LMCACHE_DRAM_GB=128 bash start_lmcache.sh --background` | 128000000000 |
   | 1024 GB 默认 | `bash start_lmcache.sh --background` | 1024000000000 |
   | 1024 GB Non-Lazy 对照 | `LMCACHE_DRAM_GB=1024 bash start_lmcache.sh --background --no-l1-use-lazy` | 1024000000000 |

   Non-Lazy 模式下无需等待 Lazy 扩容日志。启动前确认旧进程和大额内存占用已释放。可将 `--background` 换成 `--dry-run` 预览。启动后检查本轮 MP 日志中的 `allocator=non-lazy` 和进程参数。等 5556 开放、健康检查返回 healthy、配置容量与上表一致后再启动 SGLang。初始化期间端口可能尚未开放，RSS 达到目标容量不能证明初始化完成。该配置仍待 H20 验证。

   环境变量只在 MP 启动时读取。对比两种容量时，两轮都用下方诊断模式。正式压测前重启 MP 恢复默认容量。

4. 本轮只运行下面的诊断命令，替代常规推理启动命令。

```bash
bash start_dsv41_lmcache.sh --diagnose --background
```

诊断模式关闭 Prefill 和 Decode CUDA Graph，移除 Decode 捕获批量上限，保留 589824 token、900 秒和 JIT 设置。按输出的路径查看 SGLang 日志，同时用 `bash check_lmcache.sh` 观察 MP。记录两边的注册时间、首个异常或服务就绪时间。单次成功不能排除 JIT 或其他因素。正式对比时恢复默认启动命令，诊断结果单独保存。

### 预热与对照

HiCache 和 LMCache 入口都在命中探针后自动运行[全局预热](README.md#全局预热默认开启)，然后启动正式 18 组测试。正式命令不变。对照旧版时使用 `bash run_dsv41.sh lmcache --allow-flush --no-global-warmup` 或将后端换为 `hicache`。比较首轮性能时，两个条件分别从新启动的推理服务开始。

## 3. 比较结果

两次测试均使用原有 `run_benchmark_timing.sh`。每种方案测试 4096、32768、65536 输入，输出 1 token，客户端并发 1 和 8，分别验证 Cold 0%、HBM 90%、DRAM 90%。每场景预热 1 批、正式 5 批。实际前缀按服务页大小对齐。若命中探针失败，保留探针输出和服务日志，先排查缓存路径。

```bash
python3 compare_dsv41.py
```

默认读取 `results/dsv41/{hicache,lmcache}/` 中各自最新的结果目录，缺组或命中不符会报错。也可依次指定两个目录。核对打印的测试路径，输出 `results/dsv41/comparison.csv`。以 HiCache 为基准，TTFT 降幅和输入吞吐增幅为正表示 LMCache 更优。先比较 Cold，再比较 HBM 和 DRAM，结合 Prefill 与排队耗时定位差距。
