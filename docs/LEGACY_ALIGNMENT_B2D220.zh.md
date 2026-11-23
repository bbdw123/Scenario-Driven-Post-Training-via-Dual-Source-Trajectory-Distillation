# B2D220 与最终 OnSite 提交材料的对齐记录

本仓库沿用最终提交材料中的共享 CARLA 生命周期、Teacher 接管状态机、raw manifest、同帧输入映射、SHA-256 provenance、world observer、sensor retention 和规划缓存边界。B2D220 只增加官方 0.0.4 路线 inventory、`train_seed`/验证/holdout 划分、原生 B2D 结果准入和 DAgger 轮次记录。

## 固定入口

- Stage-1 采集入口沿用最终提交材料的 `source=b` 内部身份。官方 B2D XML 通过 `route_source_kind=official_b2d_v004_xml` 和独立 XML SHA 绑定。
- canonical B2D220 的 `b2d220_train` 路线清单独立保留，包含 220 条唯一路线和 132/44/44 划分。最终提交材料的 `uniad_27_train` wrapper 默认保持不变。
- 普通采集默认使用最终材料的轻量 `compact` profile，保留 `shadow + teacher_2s`、Teacher authority、事件时间线和 provenance。
- 只有训练合同明确需要原生 PlanningHead 输入时，才显式使用 `capture_profile=planner_replay` 或 `motion_planner_replay`，并在 raw finalize 后退休运行目录中的大型缓存。
- M0 保持采集使用 `uniad + takeover=off + collect_data=true + episode_role=anchor`，默认同样采用 `compact`。
- 验证和冻结测试使用纯学生、Teacher 关闭和 raw 关闭。
- 默认加速变体沿用最终材料的 `optimized_tf32`。`amp_mixed` 只在单独登记的诊断或回归中显式指定。

## 命名空间边界

旧 OnSite `competition_v1`、通用 `src/onsite_common/posttraining/v1/pool.py` 和最终提交材料的训练链路保持原有 `source=b` 语义。B2D220 训练候选通过独立准入接口和 `b2d220_train` 路线清单处理，不能把 B2D 结果写入旧 OnSite pool。

## 19359 诊断批次

`b2d220-first-dagger-20261123-r9-m0-teacher-19359` 使用了 `amp_mixed` 和 `planner_replay`，运行结果为失败诊断，raw 和日志证据保留，不进入训练池，也不作为默认协议来源。
