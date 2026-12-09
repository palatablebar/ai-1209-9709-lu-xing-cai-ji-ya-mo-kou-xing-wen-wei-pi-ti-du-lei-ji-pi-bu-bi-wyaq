# 系统架构设计 (`extrude_die_align`)

## 1. 业务背景与数值稳定性目标

卧式铝型材挤压生产中，铸棒加热温度（约 450–510 °C）、挤压速度、盛锭筒温度与模口出口型温共同决定型材表面质量和模具热疲劳寿命。在线补偿模型需要根据持续流入的多压机传感批次更新温升补偿权重，并及时触发表面撕裂风险拦截与模具退火提醒。

在多机台并发接入和微批调度环境下，系统必须满足以下工程约束：

1. **批处理形态无关性**：无论是单条顺序处理、带补齐槽位的微批流式累积、全量整批处理、乱序到达还是跨多压机分片并行归约，同一逻辑批次产生完全一致的归一化统计量、梯度更新量与补偿权重。
2. **大基准偏移与退化输入鲁棒性**：高温物理量叠加微小温升波动时避免有效数字丢失；热电偶断线哨兵读数、非有限值以及零方差稳态段不得污染模型参数。
3. **跨模块规则版本传播与回滚隔离**：规则版本与乐观锁修订号从状态账本向下游特征清洗、分片归约、动量累积、风险门控与审计对账全程透传；发生参数回滚或迟到批次撤回时，陈旧批次与中间累积状态立即冻结。

## 2. 模块分层与单向依赖关系

系统在 `src/extrude_die_align/` 下划分为 9 个职责独立、无环依赖的规范子包（另有 `press_sharing`、`press_share_group`、`press_compensation_share`、`press_cohort`、`press_grouping` 五个纯别名包，均 re-export `press_share_cohort` 的同一实现）：

- `extrude_state_wal`：底层 SQLite WAL 持久化账本，管理规则版本、检查点快照、批次幂等记录、修订号乐观锁及冻结状态表。
- `billet_batch_in`：批次数据接入、物理时间窗裁剪过滤、规范样本排序与微批补齐切分。
- `ram_padding_zero`：热电偶哨兵检测、非有限读数隔离、填充零贡献掩码与带下界保护的特征统计归一化。
- `die_shard_combiner`：按压机分片与规范键哈希分桶，执行微批和分片间的确定性统计量与梯度和归约。
- `profile_temp_accum`：绑定规则版本摘要的动量梯度累积器，负责学习率衰减调度、梯度范数裁剪与仅在有效样本非空时推进权重步数。
- `tearing_risk_gate`：区分传感器异常离群棒料与高负荷长尾样本，计算表面撕裂风险分值与模具退火触发条件，并在版本过时时拦截提交。
- `press_share_cohort`：压机级共用补偿判定（顺序无关稳健签名 + 并查集确定性聚类）、压机级隔离防火墙、逐压机指名退火提醒，以及补偿与提醒同版原子发布的版本注册表；队列内复用 `ram_padding_zero` 矩/归一化、`die_shard_combiner` 精确归约与 `profile_temp_accum` 动量更新，因此队列补偿天然继承批不变性。
- `die_check_audit`：批前/批后数值对账核验、可观测偏差指标生成以及回滚/撤回审计水位同步。
- `billet_bench_fuzz`：串联完整挤压对齐流水线，并提供五态数值对拍器、故障回放集（含 `press_share_cohort` 隔离防火墙/指名提醒/五形态一致性场景）与线性复杂度压测入口（含千根铸棒 2× 用时/内存预算的 `run_press_share_bench` 与 `press-bench` CLI）。

顶层入口仅包含 `cli.py` 与 `http_api.py`，通过各子包公开接口编排执行。

## 3. 版本传播与回滚隔离链路

1. 调用方发起批处理前，先从 `extrude_state_wal` 读取当前激活的 `DieRulePolicy`、权重检查点与全局 `revision`。
2. `ram_padding_zero`、`die_shard_combiner` 与 `profile_temp_accum` 共同绑定该 `rule_version` 与参数摘要 `policy_digest`；若权重状态所绑定的摘要与当前激活策略不一致，动量速度向量强制清零重置，防止跨版本动量残留。
3. `tearing_risk_gate` 与 `die_check_audit` 核对批次携带的 `rule_version` 与 `expected_revision`；若在计算期间发生规则升级、回滚或目标批次已被撤回，提交阶段将返回冲突并冻结陈旧结果。
4. 执行 `rollback_to_revision` 或 `retract_batch` 时，`extrude_state_wal` 在 `BEGIN IMMEDIATE` 事务内恢复目标检查点权重并把受影响批次标记为 `frozen`，确保后续请求无法复用失效状态。

## 4. 压机共用补偿、隔离与同版发布设计 (`press_share_cohort`)

### 4.1 问题分解与决策原则

多压机同批校核存在两个相互冲突的失效模式：把所有压机混成一个模型时，一台持续过热压机会通过共享统计量与梯度带偏邻机补偿；而低产压机单独立模时样本不足、方差大，容易误报，若为攒够样本而延迟报警又会耽误退火。设计把三个决策分离，避免互相绑架：

- **共用范围（补偿谁与谁共享）**：只依据顺序无关的压机级证据做确定性聚类，证据来自规范排序后的聚合（`math.fsum`/Decimal 矩），不依赖到达顺序、微批切分或哈希分片。
- **压机级隔离（谁的读数不得进入健康补偿）**：采用带证据门槛的稳健规则（重复越限读数、持续高温均值、高隔离占比、稳健签名离群），把“持续异常的压机”与“单条极端棒料”区分开；后者仍由既有样本级 `quarantine_z`/`long_tail_z` 机制处理。
- **逐压机退火提醒（该停哪台）**：直接基于每台压机自己的实测/预测峰值温度与风险分，单条越限即生成指名 `press_id` 的提醒，不受样本量门槛约束。

低产压机（有效样本少于 `min_core_samples`）不参与核心聚类的距离投票，而是附着到最近的核心兼容队列；若整支机队都低产，则全部并入单一共用队列——用队列的样本池换取稳定补偿，从根上消除“低产单机误报”。

### 4.2 隔离防火墙的数值保证

每个队列使用**仅含其成员**的槽位重新计算偏移矩与归一化统计，再经 `DieShardCombinerService` 归约、`ProfileTempAccumService` 更新。因此被隔离压机（`ISOLATED-<press>` 单压机队列）的数据只进入它自己的队列，绝不进入任何 `COHORT-*`。测试以“健康机子集单独校核”对照“健康机 + 被隔离过热机合并校核”，断言健康队列的权重、偏置、动量、步数与 `reduction_digest` 逐位相等；`consistency_digest` 同时固化共用映射、全部队列补偿与全部提醒，任何乱序或微批大小变化都得到同一摘要。

### 4.3 并发同版发布

`PressCompensationPublication` 是不可变快照，携带单一 `version` 与 `publication_digest`，且报告内每个 `GroupCompensation.publication_version` 与每条 `PressAnnealAlert.publication_version` 都等于该版本。`PressShareCheckService.check_and_publish` 用一把 `RLock` 把“读取上一版队列状态 → 确定性计算 → 分配 `version=current+1` → `Registry.publish` 原子换版”串成临界区；`PressCompensationRegistry` 自身另有锁保护当前指针与版本计数，`current()` 只返回完整不可变对象。于是：

- 并发校核得到连续、不重复的版本号，每个版本内部补偿与提醒同版自洽；
- 读侧（HTTP `GET press-publication`、`GET state`、并发读者线程）永远不会观察到新补偿配旧提醒的撕裂态；
- 版本缺口/同版本异载荷由 `PressPublicationConflict` 拒绝，同载荷重放幂等。

经 `ExtrudePipelineRunner.run_batch` 或 `/api/v1/extrude/press-checks` 的发布还会在 WAL 审计账本写入 `press_share_publish` 事件（含版本、两个摘要、停压机清单与分组），与既有版本/审计链路一致。

### 4.4 复杂度与 2× 预算

每条观测在一次校核中恰好经历一次掩码、一次队列矩累积、一次归一化、一次归约与一次逐压机风险聚合；压机数 P 是车间级小常数，聚类为 O(P²) 且 P 不随 N 增长，证据/报告均为 O(N) 时间与 O(N) 槽位（峰值只额外保留一个队列的归一化槽位集）。`billet_bench_fuzz.run_press_share_bench` 对 1000 根铸棒用同一 `tracemalloc`/`perf_counter` 方法学对比现版 `_run_stateless_step`+门控链路，要求时间与峰值内存比值均 ≤ 2；当前参考场景（4 健康 + 1 持续过热 + 1 低产）实测约 0.97× 时间、0.80× 峰值内存，并在基准内联校验五种处理形态摘要一致。
