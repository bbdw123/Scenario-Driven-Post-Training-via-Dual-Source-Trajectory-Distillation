# B2D220 DAgger 轮次协议

## 目的

把旧 OnSite 后训练中的采集前准入、逐 episode 入池和反复 DAgger 迭代固定到 B2D220。该协议只管理 B2D220 的轮次元数据，不修改既有 `competition_v1` 训练池实现，也不启动闭环。

## 路线边界

- `train_seed` 132 条是唯一允许采集和入训练池的路线。
- `iterative_validation` 44 条只做纯学生验证、轮次选择和早停。
- `frozen_holdout` 44 条只在最终模型冻结后做主结果评估。
- 全部路线必须来自同一份官方 v0.0.4 XML 和同一份 canonical inventory。

## 采集前计划

每轮的 `collection_plan` 必须记录以下字段

- `round_index`
- `input_student_checkpoint_sha256`
- `previous_selected_checkpoint_sha256`
- `collection_route_ids`
- `collection_roles`
- `validation_route_ids`
- `holdout_route_ids`
- `collection_split=train_seed`
- `drive_mode=shadow`
- `takeover_mode=teacher_2s`
- `collect_data=true`
- `validation_teacher_enabled=false`
- `holdout_collection_enabled=false`
- 唯一的 `rollout_id`
- `is_new_student_rollout=true`

第一轮的输入是官方 M0。后续轮次的输入必须等于上一轮 promotion gate 选出的学生 checkpoint。若输入 checkpoint 没有变化，或者没有新的 rollout ID，不能宣称进入新的 DAgger 轮次。

第一轮的 `collection_roles` 必须同时包含 `teacher_takeover` 和 `m0_anchor`。前者表示 M0 学生遇到困难时由 Teacher 真实接管并记录纠正目标，后者表示 M0 学生正常自主行为的原生规划目标。Teacher 不替代学生运行整条路线，M0 anchor 也不能通过 Teacher 纠正池接口入池。

## Episode 入池

Teacher 纠正 episode 必须来自当前学生 rollout，包含真实 Teacher authority、同帧 observation、六点规划命令、控制器输入、时间线、raw manifest、地图和结果来源。M0 保持 episode 需要单独记录 `sample_role=m0_anchor`，目标来自同一输入下的 M0 原生规划输出。

每个 round 的 pool snapshot 必须记录

- 当前输入学生 checkpoint SHA
- 新接收的 episode IDs
- 旧轮次 episode IDs
- raw manifest 和正式结果 SHA
- Teacher、collector、地图、路线和标签来源
- 本轮冻结 dataset manifest SHA

当前轮次不得复用旧 episode，旧 pool 和旧 dataset 不得原地改写。

## 训练与验证

训练使用截至当前轮的累计合格样本。当前轮新增样本单独保留，供当前轮的监督或 preference 阶段使用。训练结束后必须完成完整权重导出、非规划参数冻结检查和来源链核验。

验证必须满足以下条件

- 纯学生模式
- Teacher 接管关闭
- raw 采集关闭
- 只使用 `iterative_validation`
- 使用本轮选出的 checkpoint
- 结果写入官方 B2D 评分命名空间

验证不通过时，保留当前轮全部 raw、pool、训练和评分证据。修复通用 Teacher 或接管逻辑后可创建新的 fresh attempt。驾驶能力失败不能通过重复同一采集和同一数据集冒充 DAgger。

## 最终测试

只有最后一个 checkpoint 冻结后，才允许访问 `frozen_holdout`。冻结测试禁止补采、调参、换权重和按结果重跑。完整 220 条路线运行可以作为覆盖审计，但不能反向选择最终模型。
