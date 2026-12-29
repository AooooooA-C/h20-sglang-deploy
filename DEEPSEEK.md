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

测完先停止 SERVER_PID，待退出后按需停止 LMCACHE_PID。

## 3. 比较结果

两次测试均使用原有 `run_benchmark_timing.sh`。每种方案测试 4096、32768、65536 输入，输出 1 token，客户端并发 1 和 8，分别验证 Cold 0%、HBM 90%、DRAM 90%。每场景预热 1 批、正式 5 批。实际前缀按服务页大小对齐。若命中探针失败，保留探针输出和服务日志，先排查缓存路径。

```bash
python3 compare_dsv41.py
```

默认读取 `results/dsv41/{hicache,lmcache}/` 中各自最新的结果目录，缺组或命中不符会报错。也可依次指定两个目录。核对打印的测试路径，输出 `results/dsv41/comparison.csv`。以 HiCache 为基准，TTFT 降幅和输入吞吐增幅为正表示 LMCache 更优。先比较 Cold，再比较 HBM 和 DRAM，结合 Prefill 与排队耗时定位差距。
