# 驱逐 HBM 后验证 HiCache 回读

这是本仓的实验性扩展，默认关闭。仅针对 SGLang v1.0.0、GLM-5.3-Flash、单机 TP、DP=PP=1、统一 FULL + Mamba 缓存和本地 write_through HiCache。未在 H20 上实测。接口会影响整个实例的可驱逐前缀，不能指定某一条请求。请在独占测试节点使用。

## 接口实现

两种方式二选一。临时加载用下文的 `ENABLE_HBM_FLUSH=1`，适合先验证。直接修改容器源码用 [v1.0.0 补丁](sglang-v1.0.0-flush-hbm.patch)，修改会保留到回退或容器被删除。两者使用相同的 [调度器实现](hbm_control.py)。

1. `entrypoints/http_server.py` 注册 POST 路由，`utils/auth_levels.json` 要求管理员 Bearer 密钥。
2. `managers/io_struct.py` 定义请求和响应，`managers/tokenizer_control_mixin.py` 将命令转发至调度器，`managers/scheduler.py` 注册处理函数。
3. `managers/hbm_control.py` 汇总各 TP rank 的空闲状态和缓存计数。只有全部空闲、没有受保护条目且计数一致才调用原生 `cache.evict(EvictParams(...))`，同时请求回收设备上的 KV token 与关联 Mamba 状态。
4. `mem_cache/unified_radix_cache.py` 在本次操作期间统计丢弃的未备份 token。驱逐后再次比对各 rank、设备残留量、主机池空闲量。接口不会调用 `/flush_cache`。已执行的驱逐无法回滚，仍需用探针验证回读。

## 方式一 · 直接给容器内 SGLang 源码打补丁

基于 [v1.0.0](https://github.com/sgl-project/sglang/tree/168f85b3a1d85935da845cef2dd7fdd777329db1)。先正常停止旧服务。在容器内进入本部署仓库根目录执行。脚本自动从 python3 实际导入的包定位源码，预期为 /sgl-workspace/sglang。需要 git 命令和可写的源码目录，镜像中可以没有 .git。若源码已修改，先备份改动。任一步报错都应先检查原因。

```bash
PATCH="$PWD/hbm/sglang-v1.0.0-flush-hbm.patch"
SGL_ROOT="$(python3 -c 'import pathlib, sglang; print(pathlib.Path(sglang.__file__).resolve().parents[2])')"
echo "$SGL_ROOT"
(
  set -eu
  cd "$SGL_ROOT"
  python3 -c 'import sglang; assert sglang.__version__.split("+")[0] == "1.0.0"'
  test -f python/sglang/srt/entrypoints/http_server.py
  git apply --check "$PATCH"
  git apply "$PATCH"
  git apply -R --check "$PATCH"
  python3 - <<'PY'
from pathlib import Path
from sglang.srt.managers import hbm_control
from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel
assert Path(hbm_control.__file__).resolve() == Path("python/sglang/srt/managers/hbm_control.py").resolve()
assert AUTH_LEVELS["/flush_hbm_cache"] == AuthLevel.ADMIN_FORCE
print("Loaded", hbm_control.__file__)
PY
)
```

确认出现 Loaded 后，在同一终端启动。源码已包含接口，`ENABLE_HBM_FLUSH=0` 仅关闭临时加载。此时去掉环境变量不会移除接口。使用同一个 Python 环境的 sglang serve，无需重新编译 CUDA。仅在可信网络使用管理密钥。

```bash
export SGLANG_ADMIN_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
BASE=http://127.0.0.1:10010
ENABLE_HBM_FLUSH=0 HOST=127.0.0.1 PORT=10010 \
  bash start_glm53_hicache.sh --background /home/models/GLM-5.3-Flash
# 等日志显示 ready 后执行
python3 check_hicache_hits.py "$BASE" --flush-hbm
```

回退时先停止服务，在上面设置过 PATCH 和 SGL_ROOT 的终端执行以下命令，然后按原方式重启。若检查失败，先核对源码是否有额外修改，勿强制覆盖。

```bash
git -C "$SGL_ROOT" apply -R --check "$PATCH" &&
  git -C "$SGL_ROOT" apply -R "$PATCH"
```

## 方式二 · 临时加载和验证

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

请勿把密钥写入仓库或通过不可信网络明文传输。设置管理员密钥也会影响其他管理接口的鉴权。仅在方式二中，启动脚本用临时目录和 PYTHONPATH 加载修改过的模块，原安装文件保持不变。停止服务后去掉 ENABLE_HBM_FLUSH 再启动即可关闭扩展。如果密钥仅供本次测试使用，关闭前可在启动终端执行 `unset SGLANG_ADMIN_API_KEY`，再按原命令启动。

## 判断本轮是否有效

调度器检查各 TP rank 的空闲状态和计数，调用原生 evict 回收 GPU KV 及关联的 Mamba 状态，索引随缓存管理。它不会主动重置主机池，也不会释放模型权重或将预分配的显存交还给驱动。用返回计数和请求的 cached_tokens_details 验证，nvidia-smi 占用可能不变。

| HTTP | 处理方式 |
| --- | --- |
| 200 | evicted 或 empty。核对 tp_ranks、before、after 和 unbacked_tokens。empty 表示调用前没有可驱逐项。 |
| 400 | 配置不支持。核对模型、写策略和拓扑。 |
| 401 / 403 / 404 | 核对管理员密钥和源码导入路径（方式二检查 HBM overlay），确认访问了重启后的实例。 |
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
