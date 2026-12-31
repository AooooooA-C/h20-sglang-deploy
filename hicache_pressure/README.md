# HiCache 独立实验｜用无关请求挤出 HBM

目标是复核 GLM-5.3-Flash 和 DeepSeek-V4.1-Flash 的纯 DRAM 命中结果。全程只在批次边界调用原生 `/flush_cache`。预埋后到目标请求之间只发推理请求，不调用 `/flush_hbm_cache`。独立启动和实验流程保存在本目录，沿用仓库的启动检查、请求生成、计时和统计函数，便于和原结果比较。

## 1. 启动一个模型

在已有 SGLang 1.0.0 容器的仓库根目录执行。需要独占 8 张 H20-3e、可用的 Python aiohttp、可提高到 unlimited 的 memlock。先停止之前的服务，确保 CPU 内存充足。两个模型分开跑，默认使用 127.0.0.1 和端口 10010。**所有压测都会清空整个实例的缓存。**

仅做压力实验时无需安装驱逐补丁。若要同机对照旧接口，启动时加上 `ENABLE_HBM_FLUSH=1` 启用仓库临时补丁，已经安装永久补丁时沿用原配置。下方示例开启 TP0 命中日志用于核对，正式比较两种方式请保持日志设置一致。

GLM 选这一条。

```bash
LOG_CACHE_HITS=1 bash hicache_pressure/start.sh glm53 --background
```

DeepSeek 选这一条。

```bash
LOG_CACHE_HITS=1 bash hicache_pressure/start.sh dsv41 --background
```

权重默认在 `/home/models/GLM-5.3-Flash` 或 `/home/models/DeepSeek-V4.1-Flash`。可在命令末尾追加实际权重目录。自定义端口时先执行 `export PORT=10010` 并换成实际端口。等启动日志显示服务就绪。

```bash
tail -f "$(ls -t logs/hicache_pressure/*.log | head -1)"
```

## 2. 先验证一次，再跑六组

下面以 GLM 为例。DeepSeek 改为 `MODEL=dsv41`。脚本读取对应模型最新的启动日志，若有多个实例请加 `--server-log 实际日志路径`。

```bash
MODEL=glm53
bash hicache_pressure/test_pressure.sh "$MODEL" --allow-flush --quick
```

默认页长 256 时，快速验证应看到 `expected=3584 HBM=0 DRAM=3584 storage=0 valid=True`。这条请求的 87.5% 来自页对齐，剩下 512 token 需要计算。纯 DRAM 指全部命中 token 均来自主机。快速验证没有预热，不用于正式性能结论。

```bash
bash hicache_pressure/test_pressure.sh "$MODEL" --allow-flush
```

正式实验采用固定种子 42，输入 4096、32768、65536，客户端并发 1 和 8，输出 1 token，关闭 Keep-Alive。先做两批 4K C1 的全局预热，再每组预热 1 批、测 5 批，共 135 条正式请求。前缀按页对齐，整组目标 90%。并发 8 不保证调度器合成单个 batch。只测一个场景可追加 `--input-len 65536 --concurrency 8`，筛掉 4K C1 后也会跳过对应全局预热。

## 3. 对照之前的接口驱逐

优先在**同一进程**上跑两种方式。若尚未安装补丁，第一步启动时用下列命令之一，替代普通启动命令。只在隔离的测试实例启用管理接口。

```bash
MODEL=glm53  # 或 dsv41
ENABLE_HBM_FLUSH=1 LOG_CACHE_HITS=1 bash hicache_pressure/start.sh "$MODEL" --background
```

服务就绪后依次运行。原入口必须显式传 `--dram-eviction flush`，否则也会走压力驱逐。

```bash
bash test_dram.sh --allow-flush --dram-eviction flush
bash hicache_pressure/test_pressure.sh "$MODEL" --allow-flush
```

将两次输出的 Results 目录按先旧后新传入。也可传旧 18 组结果目录，脚本只配对 HiCache 的 DRAM 行。

```bash
bash hicache_pressure/compare.sh 旧结果目录 新压力实验目录
```

新目录的 `comparison.csv` 给出两侧平均 TTFT、输入吞吐和百分比变化，计算为 (压力值 / 原值 − 1) × 100%。TTFT 为负表示更快，吞吐为正表示更高。检查 warnings 和未配对场景。历史结果若使用不同 GPU 池、共享预埋或不同预热顺序，只适合参考。建议交换顺序复测。压力流量会影响 GPU 温度、频率和后台写入，即使计时将它排除，差异也不能直接归因于补丁。

## 容量如何选择

保留 `--mem-fraction-static 0.80`，直接设置 `--max-total-tokens 589824`。缩小静态显存比例还会影响权重和其他池的可用预算。64K × 8 已需 524288 token，按每请求多留一页共需 526336 token。不要为了快速挤出而牺牲目标并发。这里对比的是可缓存的 FULL token 数，不能按整卡显存和机器 DRAM 字节直接比较。

| 模型 | 主机池 | 怎么核对 |
|---|---|---|
| GLM | `PRESSURE_GLM_GB=128`，每 rank 配置 128 GB | 读取 TP0 的 hierarchical KV host pool。之前同配置日志为 3478272 token，约 5.9 倍。Mamba 和 indexer 另看启动日志 |
| DeepSeek | `PRESSURE_DSV41_RATIO=4`，使用 hicache-ratio | 原脚本自动分配 GPU 池。这里限制设备 token 后，主机页数也随之变化。读取 TP0 的 deepseek_v4_c1 页数乘页长，默认预计 2359296 token。SWA 等分池单独分配 |

`PRESSURE_MAX_TOKENS` 可覆盖两种模型的设备上限。实验设 FULL 主机容量至少为设备的 3 倍，并覆盖压力请求与一批目标的保守预算。这是本实验的余量，不能保证其他池或淘汰策略一定保留前缀。脚本用 `/server_info` 和启动日志做预检，缺少数据或预算不足就停止。最终以逐请求命中为准。

## 每批发生什么

1. 全量清理，预埋本批独立前缀，要求预埋请求均为零命中。
2. 等待 1 秒后串行发送互不相关的长请求，每条都检查零命中。条数为设备容量除以压力长度向上取整再加 1。默认 10 条 × 65536。再等待 1 秒，可用 `--settle-s` 调整两次等待。等待仅用于缓冲异步写入。
3. 同时发送本批目标请求。逐条要求 HBM 和 storage 均为 0，DRAM 和总命中数均等于计划前缀长度。混合命中、少命中或缺失必要计数都会中止，失败组不写汇总。每批结束尝试全量清理。
4. 仅统计正式目标请求。客户端 TTFT 从发起到收到首个输出 token，输入吞吐为完整输入 token 数除以各正式批次耗时之和，包含缓存命中的 token。预埋、施压、等待、清理与预热均排除。默认整轮约 380 条辅助压力请求，耗时会明显增加。

结果在 `results/hicache_pressure/<模型简称>/<时间戳>/`。查看 `config.json` 的实际容量、`pressure.jsonl` 的预埋与压力记录、`global_warmup.jsonl` 的全局预热、`requests.jsonl` 的目标请求和 `summary.csv` 的汇总。逐请求分析时筛选 `warmup=false` 且 `valid=true`，只采用已完成组。按 rid 对照服务端日志。

```bash
grep -F '[CacheHit]' "$(ls -t logs/hicache_pressure/${MODEL}_hicache_*.log | head -1)" | tail -20
```

关注 `req.cached_tokens_device/host/storage`、`req.host_loaded_length` 和 GLM 的 `req.mamba_host_hit_length`。服务日志和响应都来自 SGLang 的统计，不能单独证明物理传输字节数。
