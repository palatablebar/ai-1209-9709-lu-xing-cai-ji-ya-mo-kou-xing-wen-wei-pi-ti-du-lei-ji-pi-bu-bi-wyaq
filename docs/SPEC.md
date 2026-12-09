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

## 2. 数值与时间窗不变量

1. **时间窗过滤**：仅保留满足 `window_start_ms - allow_late_ms <= ts_ms <= window_end_ms` 的观测记录；超出未来截止边界或超过迟到容忍下界的样本记入 `rejected_window_count` 并拦截。
2. **哨兵与补齐零贡献**：任何 `is_padding=true` 槽位、包含热电偶哨兵值（默认 `-999.0`、`-9999.0`、`9999.0`）或非有限数值（`NaN`/`Inf`）的记录在归一化阶段权重归零，且不计入均值、方差及有效梯度计数；全补齐微批不推进模型权重与步数。
3. **五态批不变性**：同一批样本在逐条、微批、整批、乱序及多分片输入模式下的更新后权重最大绝对偏差不超过 `max_parity_delta`（默认 `1e-9`）。
4. **离群与长尾分级**：标准化偏离度介于 `[long_tail_z, quarantine_z]` 的高负荷工艺样本保留并做平滑降权；超过 `quarantine_z` 的异常样本进入隔离区，不参与权重更新。
5. **退火提醒条件**：当模口工作带预测或实测峰值温度达到 `anneal_trigger_c` 或表面撕裂风险率超限时，输出 `annealing_recommended=true`。

## 3. HTTP API 契约

- `GET /healthz` -> `200 {"status": "ok", ...}`
- `GET /routes` -> `200 {"routes": [...]}`
- `GET /api/v1/extrude/state` -> `200` 返回当前规则版本、修订号、补偿权重、退火状态与冻结批次数
- `POST /api/v1/extrude/batches` -> 请求体含 `batch_id`、`expected_revision`、`rule_version`、`window_start_ms`、`window_end_ms`、`records`；正常提交或幂等重放返回 `200`，修订号冲突/版本不匹配/同 ID 异载荷冲突返回 `409`，非法输入返回 `400`
- `POST /api/v1/extrude/policies/rollback` -> 请求体含 `expected_revision`，支持按 `target_revision` 回滚或按 `retract_batch_id` 撤回；成功返回 `200`，版本冲突返回 `409`，目标不存在返回 `404`
- `GET /api/v1/extrude/audit` -> 返回最近的对账与回滚审计记录列表
