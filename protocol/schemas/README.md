# 数据协议入口

`posttraining_v1/` 是当前唯一的共享 CARLA raw 物理协议：20 Hz timeline/事件/可选 world stream 用 Parquet+ZSTD，RGB 用 JPEG，教师轨迹与 GT 等数值数组用无 object/pickle 的 NPZ，metadata/manifest 用 JSON，完整性用 SHA-256。已完成 raw episode 不因 Teacher、scorer、训练或评价器更新而覆盖。

`derived/` 保存版本化离线诊断和训练表示的 schema，包括学生轨迹在教师规则下的评估；它们引用 immutable raw 和准确的 `evaluator_namespace`，不修改闭环事实。UniAD/VAD 的 native 表示由各自 builder 实现，不是第二套 raw 协议。

旧的 `foundations/` 通用草案和 `methods/` 方法 YAML 已退役，不再是当前字段或配置的权威定义；相关规则应以本目录物理协议、`protocol/configs/` 可复用参数和 Trellis 当前规范为准。不要重新引入一次实验一个 schema/config。

每个可评分数据资产应携带 `schema_version`、`evaluator_namespace`、`generator_version`；不能把 `b2d_proxy`、教师代理分和正式 `competition_v1` 混成同一分数。每次运行的 `seed_manifest_v1` 位于自己的 `experiments/.../runtime/`，全局种子来源和应用证据见 `docs/REPRODUCIBILITY.md`。
