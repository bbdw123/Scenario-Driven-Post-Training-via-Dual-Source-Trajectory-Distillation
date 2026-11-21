# VAD 实现边界

VAD 由 `bbdw123` 维护。与 UniAD 共用 `src/onsite_common/` 的 CARLA
`posttraining_v1` 原始字段、`EpisodeCollector`、`ClosedLoopCollector` 生命周期、
actor Parquet 数值 GT、seed、路线划分、评价命名空间和 checkpoint 晋级门。
训练策略按相同阶段协议执行，但两个模型可选择不同失败场景；不同控制器的闭环
轨迹各自产生独立、不可变 episode，不能把 UniAD episode 直接冒充 VAD rollout。

VAD 实现注册后采用与 UniAD 对应的模型目录：

```text
src/onsite_vad/
├── collection/  # VAD worker、metric/传感器解码，继承 ClosedLoopCollector
├── data/        # VAD native derived builder，继承 DerivedDatasetBuilder
├── adapters/    # native 输入、target、控制映射
├── training/    # VAD 原生训练适配器，复用公共数据与权重契约
└── workflows/   # 只组织准备/Stage-1 等步骤，不复制公共生命周期
```

当前 VAD worker 与 native adapter 尚未注册，公共 CLI 对 VAD 必须明确失败。
上游参考实现位于 `third_party/upstream/Bench2DriveZoo/adzoo/vad`，不能成为
本项目临时代码或实验输出目录。共享代码、schema、split、评分与晋级规则由两人交叉审查。
