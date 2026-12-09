> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 铝型材挤压模口型温微批梯度累积与批不变对齐引擎 (`extrude-die-align`)

纯 Python 3.11 标准库实现的卧式铝型材挤压机在线模口型温补偿参数训练与版本校验服务。系统围绕棒温、挤速、盛锭筒温度与模口型温传感批次，在微批切片、跨压机分片归约、动量梯度累积、表面撕裂风险门控与模具退火提醒全链路维持数值批不变性，并通过 SQLite WAL 检查点账本实现规则版本控制与回滚隔离。

## 核心能力

- **微批接入与时间窗边界过滤** (`billet_batch_in`)：校验卧式挤压机压机号、铸棒批号与采样时间戳，拦截未来时间窗样本与过期迟到数据，并按指定微批大小切分及标记填充槽位。
- **区段特征清洗与零贡献掩码** (`ram_padding_zero`)：隔离热电偶断线哨兵值与非有限读数，消除填充槽位对批统计量及后续更新的贡献，在极高基础温度偏移下保持高精度均值/方差归一化与零方差除零保护。
- **规范哈希分片精确归约** (`die_shard_combiner`)：基于铸棒与压机规范主键确定性分桶并归约，保证逐条、微批、整批、乱序到达与跨压机分片切分下的数值完全一致。
- **规则版本绑定的动量梯度累积** (`profile_temp_accum`)：按生效模具规则版本执行微批未归一化梯度聚合、步长/动量调度、范数裁剪与统一参数更新；规则换版后自动切断旧动量复用。
- **表面撕裂门控与模具退火提醒** (`tearing_risk_gate`)：区分极端传感器异常（隔离剔除）与高温高速长尾工艺样本（平滑降权保留），并输出模口撕裂预警与模具退火建议。
- **压机共用补偿判定与压机级隔离同版发布** (`press_share_cohort`)：按压机热态/工艺签名的稳健共识确定性聚类，判断哪些压机可共用同一套温升补偿；低产压机自动并入兼容健康队列以汇聚样本、抑制单机电模型误报；持续/重复过热或签名显著离群的压机在**压机级隔离**，其读数不进入任何健康队列的归一化、梯度与动量（健康机补偿与“仅健康机”结果逐位一致）。每台压机（含隔离机与低产机）都输出**指名压机**的退火/停压提醒；共用范围、各队列补偿与提醒在乱序到达、微批大小/分片变化下摘要完全一致；补偿与提醒由不可变 `PressCompensationPublication` 在单一单调版本下原子发布，并发校核只读到同版完整快照。`press-bench` 以现版单路径链路为基准，对千根铸棒同时约束用时与 `tracemalloc` 峰值内存不超过 2 倍（实测约 0.97× / 0.80×）。
- **持久化版本账本与回滚隔离** (`extrude_state_wal`)：基于 SQLite WAL 提供规则版本快照、批次幂等去重、乐观锁修订校验、回滚与迟到批次撤回冻结。
- **批前/批后对账与五态基准** (`die_check_audit`, `billet_bench_fuzz`)：记录可观测对账偏差摘要，提供五态等价验证及线性时间与 `tracemalloc` 内存基准。

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路演示
PYTHONPATH=src python3 -m extrude_die_align.cli demo

# 运行五态一致性与异常场景回放
PYTHONPATH=src python3 -m extrude_die_align.cli fault-replay

# 运行 O(N) 吞吐与内存基准
PYTHONPATH=src python3 -m extrude_die_align.cli bench --items 1500 --batch-size 50

# 压机共用补偿判定回放（4 台健康 + 1 台持续过热隔离 + 1 台低产并入；含五态顺序/微批一致性）
PYTHONPATH=src python3 -m extrude_die_align.cli press-check --items 120

# 千根铸棒压机共用校核 vs 现版链路的用时/峰值内存 2 倍预算
PYTHONPATH=src python3 -m extrude_die_align.cli press-bench --items 1000 --batch-size 50

# 启动 HTTP API 服务 (默认端口 8000，Compose 映射 18398:8000)
PYTHONPATH=src python3 -m extrude_die_align.cli serve --host 0.0.0.0 --port 8000
```

## HTTP 接口

- `GET /healthz`：服务健康检查
- `GET /routes`：列出当前暴露的 API 路由
- `GET /api/v1/extrude/state`：查询当前生效规则版本、修订号、温升补偿权重与退火门控状态（含最新压机同版发布版本、停压机清单与共用映射）
- `POST /api/v1/extrude/batches`：提交挤压批次执行微批对齐、风险裁决与幂等落账（响应额外携带 `press_sharing` 压机共用/隔离/指名提醒块）
- `POST /api/v1/extrude/press-checks`（别名 `POST /api/v1/extrude/press-sharing`）：对多压机记录执行共用范围判定、队列补偿更新与逐压机退火提醒，并原子发布一个新版本；请求体同批次（`records`/时间窗/`micro_batch_size`），返回完整 `PressCompensationPublication`
- `GET /api/v1/extrude/press-publication`（别名 `GET /api/v1/extrude/press-sharing`）：读取最近一次同版发布（共用范围、各队列补偿、逐压机提醒、`stop_press_ids`）
- `POST /api/v1/extrude/policies/rollback`：按目标修订号回滚检查点或撤回指定批次并冻结关联下游记录
- `GET /api/v1/extrude/audit`：查询批前/批后一致性对账与审计日志（含 `press_share_publish` 同版发布审计）

## 压机共用补偿与隔离语义 (`press_share_cohort`)

批量校核把多台压机放在一起归约时，一台持续过热的压机会通过共享归一化统计与梯度带偏邻机补偿；而低产压机各自建模又因样本不足频繁误报，若等够样本才报警则延误退火。新模块把“**补偿共用判定**”与“**逐压机退火提醒**”解耦：

1. **证据与共用范围（确定性）**：先对每台压机聚合与到达顺序无关的热态/工艺签名（五维特征均值、模口工作带峰值、目标温升均值、尾部长尾/隔离计数、相对机队稳健中位数/MAD 的标准化偏差），再用带阈值的规范聚类（并查集 + 排序主键）把兼容压机归入同一 `COHORT-<digest>`；低产压机（有效样本少于 `min_core_samples`）并入最近/主兼容队列，机队全为低产时统一 pooling。签名、阈值均来自 `config/defaults.json` 的 `press_share` 块（`PressShareConfig`）。
2. **压机级隔离防火墙**：满足“≥ `min_hot_readings` 条达到退火阈值的读数 / 足够样本下平均模温持续 ≥ `sustained_hot_mean_c` / 隔离样本占比超阈 / 稳健热签名离群”的压机判为 `ISOLATED-<press_id>`，各自形成单压机队列；**健康队列的归一化矩、梯度、动量只由其成员读数计算**。因此“仅健康机”与“健康机+被隔离过热机”两次校核中，健康队列的权重/偏置/动量/归约摘要逐位相同（见 `tests/test_press_share_cohort.py::TestIsolationFirewall`）。单条极端棒料只触发样本级隔离与即时指名提醒，不会在证据不足时把整台压机踢出共用队列。
3. **提醒仍指名停压机**：每台压机（含隔离机、低产机、无有效读数机）都得到一条 `PressAnnealAlert`，含 `press_id`、`must_stop`、`risk_level`、`reason_codes`、实测/预测峰值温度、风险分与中英文处置语；`report.stop_press_ids` 即必须停压退火的压机清单，不依赖样本数门槛，单条越限即报。
4. **批不变性**：共用范围摘要 `grouping_digest` 与“范围+补偿+提醒”摘要 `consistency_digest` 在原始/乱序、`micro_batch_size=1/3/5/7/11/32`、不同分片数下完全一致；聚类与归约全部走规范排序、`math.fsum`/Decimal 精确矩与哈希桶归约。
5. **同版并发发布**：`PressCompensationRegistry` 以单调 `version` 持有不可变 `PressCompensationPublication`；`PressShareCheckService.check_and_publish` 在单锁内完成“取上版队列状态 → 计算 → 分配版本 → 原子换版”，发布物内每个队列补偿与每条提醒都盖同一 `publication_version`。并发线程/HTTP 请求只会得到版本连续、内部自洽的完整快照，读侧永不看到“新补偿配旧提醒”的撕裂状态。每次经流水线/HTTP 的发布还会向 WAL 审计账本写入 `press_share_publish` 事件。
6. **性能预算**：新增逻辑为线性趟数（每根棒恰好参与一次掩码/矩/归一化/归约/风险聚合，压机数 P 为常数级小量），不做 O(N·P) 复制。`make press-bench` 以同一方法学对比现版单路径链路的千根铸棒用时与 `tracemalloc` 峰值，要求 `time_ratio ≤ 2.0` 且 `memory_ratio ≤ 2.0`（当前实测约 0.97× / 0.80×），并顺带校验五形态摘要一致与 PRESS-05 隔离/停压结论。

Python 直连示例：

```python
from extrude_die_align import BilletBenchFuzzService, PressShareCheckService

records = BilletBenchFuzzService().generate_press_share_scenario(1000)
service = PressShareCheckService()
publication = service.check_and_publish(
    records, window_start_ms=1_700_000_000_000,
    window_end_ms=1_700_000_000_000 + 1000 * 250 + 60_000,
    micro_batch_size=50,
)
print(publication.version, publication.report.press_group_map)
print("stop presses:", publication.report.stop_press_ids)
```

> 兼容性：规范模块为 `extrude_die_align.press_share_cohort`；同时提供 `press_sharing`、`press_share_group`、`press_compensation_share`、`press_cohort`、`press_grouping` 别名包，以及 `PressSharingService`/`judge_press_sharing` 等别名，均指向同一实现。
