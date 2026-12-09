# 接口与数据契约规范 (`extrude_die_align`)

## 1. 核心数据契约

### 1.1 挤压铸棒观测记录 (`BilletObservation`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `press_id` | `str` | 卧式挤压机台编号（如 `PRESS-01`） |
| `lot_id` | `str` | 铸棒熔炼炉批号 |
| `billet_id` | `str` | 铸棒序列标识 |
| `seq_no` | `int` | 棒内采样序号 |
| `ts_ms` | `int` | 采样毫秒时间戳 |
| `billet_temp_c` | `float` | 加热棒温（°C） |
| `ram_speed_mm_s` | `float` | 挤压杆推进速度（mm/s） |
| `container_temp_c` | `float` | 盛锭筒温度（°C） |
| `die_bearing_temp_c` | `float` | 模口工作带温度（°C） |
| `extrusion_ratio` | `float` | 挤压比 |
| `exit_temp_rise_c` | `float` | 实测模口出口温升（目标标签，°C） |
| `is_padding` | `bool` | 微批补齐槽位标记（`true` 时不得参与统计与更新） |

### 1.2 规则版本与检查点 (`DieRulePolicy` / `ExtrudeCheckpoint`)

- `rule_version`: 模具补偿规则版本号（如 `die-rule-v1`）
- `revision`: 全局单调递增乐观锁修订号（初始为 `1`）
- `policy_digest`: 规则参数 SHA-256 摘要，用于校验动量缓存与规则版本一致性
- `weights`: 5 维温升补偿权重向量
- `bias`: 偏置项
- `velocity`: 5 维动量速度缓存向量
- `step`: 已执行的有效更新步数

### 1.3 压机共用补偿与同版发布 (`PressShareConfig` / `PressShareReport` / `PressCompensationPublication`)

- `PressShareConfig`（`config/defaults.json` 的 `press_share` 块）：签名稳健尺度/权重、`share_max_distance`、`min_core_samples`、`min_isolate_samples`、`min_hot_readings`、`sustained_hot_mean_c`、`isolate_deviation_z`、`isolate_quarantine_ratio` 等判定阈值；`config_digest` 绑定判定参数。
- `PressEvidence`：每台压机与到达顺序无关的聚合证据（有效/屏蔽计数、五维原始均值与标准差、模口峰值、目标温升均值、归一化均值、`max_abs_z`、normal/long_tail/quarantine 计数、越警/越退火阈值读数计数、稳健热 z 与六维 `signature`）。
- `PressSharePlan`：`assignments`（`press_id -> group_id/role`）、`groups`（`COHORT-<digest>` 共用队列或 `ISOLATED-<press_id>` 隔离单压机队列）、`isolated_press_ids` 与 `grouping_digest`。
- `GroupCompensation`：某队列在本次校核后的 `weights/bias/velocity/bias_velocity/step`、`valid_count`、`contributing_count`、`reduction_digest`、`publication_version` 与规则摘要。
- `PressAnnealAlert`：逐压机裁决，必含 `press_id`、`group_id`、`annealing_recommended`、`must_stop`、`risk_level`、`reason_codes`、`peak_die_temp_c`、`peak_effective_exit_temp_c`、`tearing_risk_score`、`action`（`stop_press_and_anneal`/`monitor`/`none`）与中英文 `message`。
- `PressShareReport`：一次校核的完整确定性结果，含 `version`（未发布为 `0`）、`grouping_digest`、`consistency_digest`（共用范围+全部队列补偿+全部提醒的规范摘要）、`groups`、`press_reports`、`alerts`、`stop_press_ids`、`press_group_map`、输入/拒绝/补齐计数与 `all_coherent`。
- `PressCompensationPublication`：不可变发布快照 `{version, published_at_ms, publication_digest, report}`；`PressCompensationRegistry` 以单调版本原子替换当前快照，`publish` 对版本缺口/同版本异载荷抛 `PressPublicationConflict`，同载荷重放幂等。

## 2. 数值与时间窗不变量

1. **时间窗过滤**：仅保留满足 `window_start_ms - allow_late_ms <= ts_ms <= window_end_ms` 的观测记录；超出未来截止边界或超过迟到容忍下界的样本记入 `rejected_window_count` 并拦截。
2. **哨兵与补齐零贡献**：任何 `is_padding=true` 槽位、包含热电偶哨兵值（默认 `-999.0`、`-9999.0`、`9999.0`）或非有限数值（`NaN`/`Inf`）的记录在归一化阶段权重归零，且不计入均值、方差及有效梯度计数；全补齐微批不推进模型权重与步数。
3. **五态批不变性**：同一批样本在逐条、微批、整批、乱序及多分片输入模式下的更新后权重最大绝对偏差不超过 `max_parity_delta`（默认 `1e-9`）。
4. **离群与长尾分级**：标准化偏离度介于 `[long_tail_z, quarantine_z]` 的高负荷工艺样本保留并做平滑降权；超过 `quarantine_z` 的异常样本进入隔离区，不参与权重更新。
5. **退火提醒条件**：当模口工作带预测或实测峰值温度达到 `anneal_trigger_c` 或表面撕裂风险率超限时，输出 `annealing_recommended=true`。
6. **压机共用范围判定**：共用分组只依赖规范排序后的逐压机顺序无关证据与 `PressShareConfig`；压机 ID 排序与并查集/最近队列 tie-break 保证确定性。低产压机（有效样本少于 `min_core_samples`）并入兼容共用队列，不得仅凭少量样本被拆成单机电模型或判为隔离；全为低产压机时统一 pooling。
7. **压机级隔离防火墙**：被判为 `ISOLATED-<press_id>` 的压机，其记录不得进入任何 `COHORT-*` 队列的归一化矩、梯度和动量；同一批数据在“剔除隔离机”与“含隔离机且其被隔离”两种输入下，健康队列的 `weights/bias/velocity/step/reduction_digest` 必须逐位相等。单条极端样本只走样本级 `quarantine/long_tail` 分级，不构成压机级隔离。
8. **提醒指名与及时性**：每台有读数的压机都有独立 `PressAnnealAlert`；任一压机实测/预测峰值越限或风险超阈即令该压机 `must_stop=true` 并进入 `stop_press_ids`，不要求累计样本数；提醒必须携带该压机 `press_id` 与停压/退火动作。
9. **压机五态不变性**：同一逻辑批在原始/乱序到达、不同 `micro_batch_size`（含 `1`）与不同分片数下，`grouping_digest`、`consistency_digest`、`press_group_map`、各队列补偿（最大绝对偏差 ≤ `max_parity_delta`，实测逐位一致）与逐压机提醒（标志/原因/温度/风险）完全一致。
10. **同版并发发布**：一次 `check_and_publish` 分配的 `version` 同时盖在报告、每个 `GroupCompensation` 与每条 `PressAnnealAlert` 上；并发校核得到连续单调版本，任一 `PressCompensationPublication.is_coherent()` 为真；读侧经 `registry.current()` 只能拿到完整不可变快照，不得观察到补偿与提醒分属不同版本的中间态。
11. **千根铸棒性能预算**：对 1000 根铸棒的压机共用校核，以同方法学测量现版单路径链路的 `tracemalloc` 峰值与用时为基准，新链路 `time_ratio ≤ 2.0` 且 `memory_ratio ≤ 2.0`；算法须保持 O(N + P·K)（P 为压机数、K=5）线性趟数，不得按压机数复制全量样本。

## 3. HTTP API 契约

- `GET /healthz` -> `200 {"status": "ok", ...}`
- `GET /routes` -> `200 {"routes": [...]}`
- `GET /api/v1/extrude/state` -> `200` 返回当前规则版本、修订号、补偿权重、退火状态、冻结批次数，以及 `press_publication_version`、`press_stop_press_ids`、`press_group_map`
- `POST /api/v1/extrude/batches` -> 请求体含 `batch_id`、`expected_revision`、`rule_version`、`window_start_ms`、`window_end_ms`、`records`；正常提交或幂等重放返回 `200`，修订号冲突/版本不匹配/同 ID 异载荷冲突返回 `409`，非法输入返回 `400`；响应额外含 `press_sharing`（该批触发的压机同版发布报告）
- `POST /api/v1/extrude/press-checks`（别名 `/api/v1/extrude/press-sharing`）-> 请求体含 `records`、可选 `batch_id`/时间窗/`micro_batch_size`/`num_shards`；执行共用判定、队列补偿更新与逐压机提醒并原子发布新版本，返回 `PressCompensationPublication.to_dict()`（顶层附 `stop_press_ids`）；非法载荷 `400`，发布版本冲突 `409`
- `GET /api/v1/extrude/press-publication`（别名 `/api/v1/extrude/press-sharing`）-> `200 {"version": int, "publication": PressCompensationPublication | null}`
- `POST /api/v1/extrude/policies/rollback` -> 请求体含 `expected_revision`，支持按 `target_revision` 回滚或按 `retract_batch_id` 撤回；成功返回 `200`，版本冲突返回 `409`，目标不存在返回 `404`
- `GET /api/v1/extrude/audit` -> 返回最近的对账与回滚审计记录列表（含 `event_type=press_share_publish` 的同版发布审计）
