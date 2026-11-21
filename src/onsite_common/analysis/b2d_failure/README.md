# B2D 公开失效证据分析

此入口只下载小型公开证据并运行 CPU 分析，不启动 CARLA、不下载传感器数据或权重。
UniAD 和 VAD 共用分析规则，模型结果分别输出；来源是先验，不是本项目实测。

## 运行

在服务器项目根目录 `/data/onsite2026-track10-uniad`：

```bash
scripts/onsite.sh failure-download --root "$PWD"
scripts/onsite.sh failure-table --root "$PWD"
env/uniad-py38/bin/python -m pytest -q tests/test_public_b2d_failure.py
```

依赖：Python 3.8+、pandas、numpy、matplotlib、pyarrow、PyYAML；测试另用 pytest。
现有 `Bench2Drive` Git 对象必须含 `download_sources.py` 指定的 commit 和 XML。
解析旧路线 JSON 使用同一快照中的 **legacy** XML，不用当前新 220 的路线编号替代。
外部 Python 文件仅作为文本读取，用 AST 解析常量，绝不执行。

## 职责和输出

| 模块 | 职责 |
|---|---|
| download_sources | 固定版本、小文件下载、源哈希登记；差异显式报错 |
| parse_v004 | 官方 aggregate 与 ability membership |
| parse_b2dzoo | 旧路线结果、缺失占位、官方人工个例 |
| parse_argus | 文献分类与运行政策；不伪造路线分数 |
| parse_teacher_taxonomy | 社区 LEAD/PDM endpoint 及同社区配对 |
| compute_priority | 分协议汇总、覆盖率、透明优先级 |
| build_canonical_table | SHA-256 校验、Parquet 写回核验、CSV 导出 |
| plot_report | 六张图和中文报告 |

来源快照：`data/external/b2d_failure_evidence/`。Canonical 数据：
`data/derived/public_b2d_failure_prior_v1/` 中四张 Parquet+ZSTD 表和来源登记。
人读产物：`reports/b2d_public_failure_analysis_v1/`。原始外部快照不覆盖；
derived 可按同一输入和配置重建。这些文件与 `posttraining_v1` raw episode 分离。

## 字段与统计口径

- 版本：每张 canonical 表保存 `schema_version`、`evaluator_namespace`、
  `generator_version`；行来源记录 commit/论文版本、protocol、evidence_level。
- A：当前官方 aggregate；B：官方旧路线；C：ARGUS 文献机制；D：社区复现；
  E：本项目实测（本次没有）。`evidence_kind` 区分 route_result、作者个例、文献机制。
- `route_result` 键：source/model/route_id（本版固定一个 source commit、rep0）。
  其余个例和文献行不能按此键去重。四组各保留 220 个路线位置。
- `success`：Completed、completion≥99.99，且没有已映射 infraction；忽略
  min_speed warning。`ds100_success` 单独保留，与社区 DS100 口径对齐。
- 缺失 score/事件/成功标志为 null；空 endpoint 为 `infra_unusable=true`，
  `runtime_crash=null`，不能猜测 crash/hang。TickRuntime 属于 timeout。
- `failure_rate` 分母为有效可观测路线；同时保存 expected、coverage、
  缺失视为全成功/全失败时的上下界，以及全位置未证明成功率。
- `failure_types` 保留多标签，`failure_type` 为互斥主类型。碰撞优先于交规、
  blocked、timeout。outside_route_lanes 仅映射为 offroad/越线代理。
- `teacher_solvable` 对独立 UniAD/VAD 行留空；只在社区 LEAD/PDM 有效交集内配对。
  Family expert success 是迁移先验，不证明本项目 corrective-state teacher 有效。
- current weakness 按 family 所属官方 ability 去重后取均值，不伪造当前逐 family 分数。
  严重性/优先级权重是分析约定，绝不是比赛评分。
- `Priority A` 只批准优先做本地验证；验证集 exact routes 禁止用于梯度训练。
  数据不全时禁止零填充、禁止假定成功、禁止晋级 A。

阈值/权重在 `reports/b2d_public_failure_analysis_v1/reproduction.yaml`；判定实现和对应测试必须一起维护。
升级来源或分析规则时创建新快照/版本，不悄悄改变现有证据含义。
