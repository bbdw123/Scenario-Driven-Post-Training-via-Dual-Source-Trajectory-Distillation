# 官方评价边界

`competition_v1` 是最终闭环评价、回归、报告及模型晋级的正式命名空间；
`b2d_proxy` 和 `teacher_candidate_proxy_v4` 仅作诊断，不能替代正式分。
官方 `EvaluationSystem` 源码只读保存在 `third_party/official_evaluation/competition_v1/`。
2026-09-15 对官方最新 `competition-main` 的 83 个评分源码/文本文件逐项校验均相同，
因此保留当前评分实现及原公式；来源和文件 SHA 见
`protocol/manifests/sources/official_trajectory_20260915.json`。

CARLA 运行使用官方未改动的 UniAD CSV 轨迹包装器，逐帧生成 `ego.csv`、
`background.csv`。本层 `official_inputs.py` 只验证单次输出目录，并把同次
leaderboard `result.json` 原样复制为 `eval_<实际控车者>_route<ID>.json`，把选中 CARLA
地图的真实 OpenDRIVE 字节复制为 `Town*.xodr`。它不生成 ego/background、
不修改任何评价公式，也不把 B2D 分数转换成比赛分。
`competition_v1.py` 调用官方 `competition_evaluate.py` 后，正式输出位于该次
`experiments/.../results/competition_v1/`，输入来源与 SHA-256 由
`competition_v1_inputs.json` 绑定。缺少任一正式输入或官方依赖时明确失败。

所有模型共用 `EvaluatorAdapter` 和这份离线输入契约；UniAD/VAD 可以有不同的
CARLA 代理。Teacher v4 的固定外部 PDM 控制绑定位于 `teacher/v4/control_backend/official_bridge/`，把已登记的代理绑定到
官方原样 CSV 包装器；本项目只实现代理接口，不重新实现 CSV 写入。VAD 尚无
已登记的官方轨迹代理，不能声称具备相同导出能力。每次完整闭环仅生成
`report/closed_loop_scores/{b2d_proxy,competition_v1}.json` 两份报告，均写
实际 `control_authority`；shadow 的教师候选诊断分不能冒充教师闭环分。
已安装的 `onsite.json` 在官方指定位置保持普通文件，运行前验哈希，不进入 Git。
