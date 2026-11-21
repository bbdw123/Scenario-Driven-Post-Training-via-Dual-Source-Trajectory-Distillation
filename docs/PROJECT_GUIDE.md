# 项目操作指南

权威项目位于服务器 /data/onsite2026-track10-uniad。本地 WSL 通过 ssh onsite 控制服务器。代码只推送选手私有 Chenbw0/onsite-2026-10；官方上游只读。

先看 [当前进展](PROGRESS.md)、[架构](ARCHITECTURE.md)、[目录契约](ARTIFACT_LAYOUT.md) 与 [B 卷后训练](POSTTRAINING_PIPELINE_V1.md)。原始数据字段见 [posttraining_v1](../protocol/schemas/posttraining_v1/README.md)。

当前采集每次指定两条 B 卷路线：

~~~bash
bash src/onsite_uniad/workflows/stage1/collection/collect.sh \
  --route-id 6601 --route-id 6605 --series-id b-ROUND-BATCH
~~~

默认是 shadow、teacher_2s、双 worker 和 raw 采集。先加 --dry-run 检查请求；正式运行后用 scripts/onsite.sh series-status 查看。完成后按场景验收原始 manifest、接管监督与 competition_v1，再逐条用 scripts/onsite.sh posttraining --mode pool-add --round-index 1 --episode PATH 收入轮次池。原始采集失败或 Teacher 未有效救回时，保留诊断事实但不入训练池。只修通用 Teacher/接管逻辑，重试失败路线，不抹掉已验收的数据。

训练按学生轮次读取 data/posttraining/b/round-NN/，不猜旧 B2D 或 derived 路径。首轮锚定官方 M0；后续轮次显式指定上一轮学生权重。训练后的效果只用纯学生 competition_v1 与用户已保存的 M0 基线比较。Teacher 辅助采集分不是学生提升证据。
