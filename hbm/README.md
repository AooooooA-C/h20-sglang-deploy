# 驱逐 HBM 后验证 HiCache 回读

这是本仓的实验性扩展，默认关闭。仅针对 SGLang v1.0.0、GLM-5.3-Flash、单机 TP、DP=PP=1、统一 FULL + Mamba 缓存和本地 write_through HiCache。未在 H20 上实测。接口会影响整个实例的可驱逐前缀，不能指定某一条请求。请在独占测试节点使用。

## 启用和验证

在容器内进入仓库根目录。按[启动说明](../README.md)确认原服务 PID 并正常停止旧服务。以下命令在同一个 Bash 终端执行，示例仅监听本机。保留原有容量配置，若要测试并发 8，先参照主文档调整启动参数。

```bash
export SGLANG_ADMIN_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
ENABLE_HBM_FLUSH=1 HOST=127.0.0.1 PORT=10010 \
  bash start_glm53_hicache.sh --background /home/models/GLM-5.3-Flash
BASE=http://127.0.0.1:10010
# 等启动日志出现 ready，再执行
curl -fsS --noproxy '*' "$BASE/health"
python3 check_hicache_hits.py "$BASE" --flush-hbm
```

脚本预热 4096 tokens，立即复用，调用一次管理接口，再换后缀回读。最后一条请求应显示 `prompt=4352 HBM=0 DRAM=4096 storage=0` 并输出 PASS。这里的 94.12% 用于验证路径。无需发送 `--evict` 的长请求。不能仅凭 HTTP 200 判断 DRAM 命中。

自行构造请求时，在预热结束、正式计时开始前单独调用。等待响应成功后再发测量请求。

```bash
printf 'Authorization: Bearer %s\n' "$SGLANG_ADMIN_API_KEY" | \
  curl --noproxy '*' -sS -i -X POST -H @- "$BASE/flush_hbm_cache"
```

请勿把密钥写入仓库或通过不可信网络明文传输。设置管理员密钥也会影响其他管理接口的鉴权。每次开启扩展时，启动脚本用临时目录和 PYTHONPATH 加载修改过的模块，原安装文件保持不变。停止服务后去掉 ENABLE_HBM_FLUSH 再启动即可关闭扩展。如果密钥仅供本次测试使用，关闭前可在启动终端执行 `unset SGLANG_ADMIN_API_KEY`，再按原命令启动。

## 判断本轮是否有效

调度器检查各 TP rank 的空闲状态和计数，调用原生 evict 回收 GPU KV 及关联的 Mamba 状态，索引随缓存管理。它不会主动重置主机池，也不会释放模型权重或将预分配的显存交还给驱动。用返回计数和请求的 cached_tokens_details 验证，nvidia-smi 占用可能不变。

| HTTP | 处理方式 |
| --- | --- |
| 200 | evicted 或 empty。核对 tp_ranks、before、after 和 unbacked_tokens。empty 表示调用前没有可驱逐项。 |
| 400 | 配置不支持。核对模型、写策略和拓扑。 |
| 401 / 403 / 404 | 核对管理员密钥和启动日志中的 HBM overlay，确认访问了重启后的实例。 |
| 409 | 尚未驱逐。探针仅对 busy 和 protected 等待重试，最长约 60 秒。rank_mismatch 需检查各进程日志。 |
| 422 / 500 | 丢弃本轮。可能有未备份项、残留、主机池计数变化或进程异常。检查日志和响应，必要时重启并重新预热。 |

驱逐不能为尚未备份的条目补建 DRAM 副本。执行后发现异常不会自动回滚。主机池空闲量不变也无法证明每条数据都保留，必须检查实际回读。正式压测时，同批使用互相独立的前缀，避免前一个请求把后续请求的前缀带回 HBM。跨轮复用同一组前缀时，每轮测量前重新驱逐。预热、驱逐和等待时间均排除在 TTFT 和吞吐统计之外。

## 使用 AISBench 自构数据

按 [AISBench Prefix Cache 插件文档](https://github.com/AISBench/benchmark/blob/536490efd87b05885a4a60ea6884286e59e96855/docs/source_zh_cn/advanced_tutorials/prefix_cache.md) 安装并配置 scenario.json，选择相同的模型 tokenizer。可在独立环境离线生成，再把请求文件复制到测试容器。

```bash
ais-bench-prefix-cache prepare --mode text --scenario ./scenario.json
# 在服务所在容器中，把路径换成实际生成的文件
python3 check_hicache_hits.py "$BASE" --flush-hbm --aisbench-jsonl ./example.requests.jsonl
```

探针仅读取首行 question 文本，调用服务的 /tokenize，按实际长度的 90% 向下对齐到 256 tokens 构造预热前缀。4096 tokens 对应 3584 tokens（87.5%）。它只验证单条回读，不执行完整场景或统计 TTFT。该版本插件的在线 run 流程依赖 vLLM 接口，不能直接代替上述驱逐和分层计数检查。

## 离线检查

```bash
python3 -m unittest -v test_flush_hbm
python3 hbm/prepare.py --check-source /sgl-workspace/sglang/python/sglang
```
