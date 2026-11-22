# B2D M1 实验框架

## 研究问题

本实验验证场景感知的特权教师后训练能否提升端到端模型在未参与采集路线上的官方驾驶得分。VAD 与 UniAD 使用相同的模型无关路线划分、相同的最终闭环入口和相同的官方评分器。两种模型分别保存自己的 checkpoint、输入缓存、教师记录和训练池，不能将两个模型的帧混成一个训练池。

## 路线划分

官方 B2D220 inventory `protocol/manifests/inventory/b2d220/b2d220_route_inventory_v1.json` 以官方 Bench2Drive v0.0.4 XML 为唯一路线来源。该 XML 包含 220 条唯一路线，实际观察到 42 个场景类型，路线数量按场景类型不均衡。项目使用种子 `20260913` 对每个场景类型内的路线稳定排序，再通过全局配额得到 132 条 `train_seed`、44 条 `iterative_validation` 和 44 条 `frozen_holdout`。对应的 canonical holdout manifest 仍需在路线身份核对和公开 M0 基线登记后生成。B2D v0.0.4 的 1100 条训练 clip 是另一套数据来源，不能代替 220 条路线，也不能直接作为这套闭环采集入口。

| 用途 | 路线数 | 是否采集教师纠正数据 | 是否参与训练 | 是否用于最终得分 |
| --- | ---: | --- | --- | --- |
| 训练集 `train_seed` | 132 | 允许，仅限这里 | 允许 | 作为补充报告 |
| 验证集 `iterative_validation` | 44 | 禁止 | 禁止 | 用于选定训练轮数与配方 |
| 测试集 `frozen_holdout` | 44 | 禁止 | 禁止 | 主结果 |

每个场景类型内的路线按固定哈希顺序分层分配，再用确定性的全局配额校正得到 132/44/44。所有 Town、road identity、场景和天气字段必须按 canonical route identity 检查，不能跨集合复制。此前的 154/33/33 provisional manifest 和旧的 44 场景族 inventory 不作为论文主划分。VAD 与 UniAD 共享这套官方路线归属，公开官方汇总成绩作为 M0 基线，不用本地重跑替代公开登记。

最终测试的主结论使用 44 条冻结路线，且每个场景族恰好一条。全部 220 条路线可以作为冻结模型的完整运行报告，但不能用完整运行结果反过来选择训练路线或调整超参数。这样得到的是固定 B2D220 内的 route-level holdout 泛化，不应表述为完整跨地图均衡泛化。

## 第一轮采集路线

第一轮不直接采集全部 132 条训练路线，先覆盖不同失败机制和地图，检查采集链路与训练池质量。以下路线来自当前 provisional train 候选，待 canonical 3/1/1 manifest 填充后再次核对，不能绕过最终归属。

如果必须做最小可行版本，则从每个场景族的 3 条 `train_seed` 路线中选 1 条，共 44 条，明确标注为“困难样本子集训练”，不能把它等同于完整 132 路训练集实验。

| 路线 | Town | 场景 | 选择理由 |
| ---: | --- | --- | --- |
| 3475 | Town13 | VehicleOpensDoorTwoWays | 已有低分完整路线 |
| 3740 | Town13 | VehicleTurningRoutePedestrian | Agent blocked |
| 4104 | Town12 | SignalizedJunctionLeftTurn | Agent blocked |
| 4721 | Town12 | SignalizedJunctionLeftTurn | 低分但完整结束，作为同类对照 |
| 7841 | Town12 | NonSignalizedJunctionRightTurn | 低分完整路线 |
| 9102 | Town12 | OppositeVehicleTakingPriority | Agent blocked |
| 9646 | Town12 | VehicleTurningRoute | Agent blocked |
| 11177 | Town12 | VehicleTurningRoutePedestrian | 低分完整路线 |
| 12791 | Town12 | BlockedIntersection | 低分完整路线 |
| 15071 | Town12 | VanillaSignalizedTurnEncounterGreenLight | Agent blocked |
| 16390 | Town12 | VanillaSignalizedTurnEncounterRedLight | 红灯相关行为 |
| 24519 | Town05 | ParkingCrossingPedestrian | Agent blocked |
| 24207 | Town06 | SequentialLaneChange | 低分完整路线，补充跨 Town 场景 |
| 27005 | Town03 | NonSignalizedJunctionLeftTurn | 低分完整路线，补充跨 Town 场景 |
| 27870 | Town04 | VanillaNonSignalizedTurn | Agent blocked，补充跨 Town 场景 |
| 35243 | Town13 | SignalizedJunctionLeftTurnEnterFlow | 与 35330 形成同类路线对照 |
| 35418 | Town12 | CrossingBicycleFlow | Agent blocked，补充弱势交通参与者场景 |

这些路线是第一轮候选，不是最终训练池。`TickRuntime`、UE4 崩溃和其他基础设施失败路线先进入诊断清单，不直接作为纠正监督。11658 和 35330 属于 v0.0.4 验证路线的链路 smoke/pilot，不在 B2D220 inventory 内，不能加入这 220 条路线的训练、验证或测试池。它们只用于检查采集器、Teacher 接管流和 raw 格式。

## 每条训练路线采集两类数据

### 纠正池

对训练集中的低分行为路线使用

```text
drive_mode=shadow
takeover_mode=teacher_2s
collect_data=true
capture_profile=planner_replay
```

保存学生模型实际前向、教师 shadow 输出、教师实际控制、接管时间窗、接管原因、规划轨迹、六路相机、传感器帧号、标定、车辆状态、交通灯状态、路线几何、地图 OpenDRIVE、事件时间线、官方 CSV、原始评分结果、随机种子和所有 SHA-256。教师控制的帧才能进入纠正池。教师只观察而没有实际控制的帧不能伪装成纠正标签。

采集接口保持传感器约 20 Hz、重型规划回放约 10 Hz。纠正池可以对连续静止或完全重复的教师片段做有界稀疏化，但必须保留事件前后窗口和接管边界。保持池不做同样的稀疏化，保留 M0 anchor 的完整目标覆盖。

### 保持池

从相同训练集内选择完成度和官方得分较高的正常路线，使用纯学生 M0 anchor 采集

```text
drive_mode=uniad
takeover_mode=off
collect_data=true
capture_profile=planner_replay
episode_role=anchor
```

保持池必须使用 M0 的原始规划目标。不能从学生自己的预测反推保持标签，也不能把教师帧和 M0 保持帧混在同一个角色里。VAD 与 UniAD 都要有保持池，否则无法区分纠错收益和原有能力遗忘。

训练池按 `model × split × episode_role` 分目录。纠正池和保持池分别统计有效帧与有效规划点，训练时先在角色内求均值，再按预先登记的权重合并，避免保持帧数量淹没纠正信号。

## 采集准入

每条路线先通过采集前路线准入，再通过采集后 episode 入池审核。两道门都通过后，数据才可以进入训练池。

采集前路线准入包括

1. 路线属于 `train_seed`，且 route identity 与官方 XML、Town、road identity、场景和天气字段一致。
2. 当前学生 checkpoint、代码提交、配置、seed、地图和 XODR SHA 已冻结。
3. CARLA、端口、GPU、显示、磁盘和项目锁通过资源检查。
4. 当前轮次、batch、dataset、run identity 与采集学生 checkpoint 绑定。
5. 验证集和冻结测试集未开启 Teacher 采集、raw 标签采集或训练数据写入。

采集后 episode 入池审核包括

1. 原生 worker 和批次退出记录可追溯。
2. 路线、Town、地图 OpenDRIVE、官方 XML 和 checkpoint SHA 一致。
3. raw manifest 为 `complete`，六路相机与规划回放数量匹配。
4. 教师接管帧有真实 shadow 记录、控制权字段和有效时间戳。
5. 事件、车辆状态、交通灯、路线几何和学生输出均可关联到同一帧。
6. 运行失败与基础设施失败分开。`TickRuntime` 不直接当作模型错误样本。
7. 训练池、原始 raw、正式评分结果和诊断日志分目录保存。
8. 正式路线结果完整、评分可审计、硬违规为空，native replay 和 selected sample 审核通过。
9. Teacher 版本、collector 提交、标签来源、路线、地图、seed 和 checkpoint 没有混用。
10. episode 没有在当前轮次或更早轮次重复入池。

采集失败的路线保留原始诊断。只有 CARLA、UE、端口或依赖等已确认的基础设施故障，且旧进程已经完全退出，才允许创建新的 fresh attempt。驾驶 partial、blocked、collision 和低分结果不能通过无变化重跑来追分。

## 训练与验证流程

1. 完成全部 220 条 M0 基线，固定官方 XML、模型 SHA、随机种子和评分器版本。
2. 只在 132 条训练路线中采集纠正池和保持池。
3. 训练规划分支。纠正目标来自 Teacher，保持目标来自 M0 anchor。两类损失分角色计算，再按预先登记的权重合并。
4. 只用 44 条验证路线选择训练轮数、学习率、纠正与保持比例。验证路线只做纯学生闭环，不采教师接管数据。
5. 冻结 checkpoint 后，在 44 条测试路线进行一次正式纯学生闭环。测试阶段不允许换模型、补采、调参或按结果重跑。
6. 最后用同一冻结 checkpoint 跑完整 220 条路线，作为工程覆盖报告，不替代 44 条测试集主结果。

### DAgger 轮次

第一轮是 **M0 学生 rollout 加 Teacher 纠正的 DAgger 轮次**。M0 学生先在 `train_seed` 上自主运行，Teacher 只在困难状态接管并记录纠正目标。同时从 M0 正常自主行为建立 `m0_anchor` 保持池。第一轮必须同时具备 `teacher_takeover` 和 `m0_anchor` 两类数据，不能只采 Teacher，也不能让 Teacher 代替学生跑完整路线。

完成第一轮训练后，验证路线只用于纯学生选择。若验证结果仍显示困难场景没有改善，下一轮必须使用上一轮选定的学生 checkpoint 在 `train_seed` 上重新 rollout，再采集新的 Teacher 纠正 episode。M0 保持池作为冻结锚点继续保留，不因后续学生变化而改写。

每个后续轮次都需要独立的 collection plan、rollout、Teacher supervision、pool snapshot、dataset manifest、训练结果和纯学生验证结果。旧轮次 raw 和冻结 dataset 只读保留。累计轮次用于 imitation，当前轮次用于当前轮监督或 preference。只在旧数据上增加 epoch 不构成新的 DAgger 轮次。

每轮验证完成后，只有通过 promotion gate 的学生 checkpoint 才能成为下一轮的采集输入。`iterative_validation` 不能生成训练标签，`frozen_holdout` 在最终冻结前不能被访问。

## 结果口径

主指标是官方综合 Driving Score 及其配对变化。路线完成率只作为辅助诊断，不能替代综合得分。技术失败、Agent blocked、碰撞、红灯和其他终止原因分别保留。统计单位是路线，不是帧。最终报告使用路线级配对 bootstrap 或按 Town/场景分层的置信区间，不能把同一路线的数千帧当成独立重复。

VAD 与 UniAD 的训练损失不直接比较绝对数值。两者只在相同路线、相同官方评分器、相同纯学生闭环条件下比较 Driving Score、安全/合规分项和失败类型。

## 不允许的做法

- 不从验证集或测试集采集教师纠正帧。
- 不用教师接管后的路线分数作为学生模型成绩。
- 不把 TickRuntime、缺失评分器或地图加载失败写成模型驾驶失败。
- 不把已有 11658、35330 raw 自动加入训练池，必须重新通过准入 manifest。
- 不根据测试结果挑选路线、重跑低分路线或调整训练配方。
- 不只保存视频。视频可以用于展示，训练和审计必须保留原生结构化记录。
