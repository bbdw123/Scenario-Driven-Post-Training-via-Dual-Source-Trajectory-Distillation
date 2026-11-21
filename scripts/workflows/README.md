# 公共 workflow 入口

这里仅保存 UniAD/VAD 共用的薄 shell。`collection/collect.sh` 调用统一 `scripts/onsite.sh series-status launch` 和同一 `closed-loop-series` 调度器，要求明确指定 `--model uniad|vad --stage validation|stage1 --source b2d|a|b --drive-mode uniad|teacher|shadow`。路线池、子集、权重、采集、加速、资源、暂停和恢复均通过参数传递；没有模型/来源默认值。

`prepare/02_resource.sh` 与 `stage1/01_audit.sh` 分别是公共资源检查和采集审计步骤。每个模型的阶段性步骤放在自己的 `src/onsite_<model>/workflows/`，与 Python 执行模块相邻，只向公共 CLI 传参数。UniAD 的入口见 `src/onsite_uniad/workflows/stage1/collection/collect.sh`，默认运行已核验的 81 条 Stage-1 训练路线；可加 `--max-routes N --dry-run` 先做只读预检，或 `--pause-after N` 安全暂停后按固定批次续跑。纯 UniAD/Teacher 默认只评分，只有 shadow 默认采 raw。

运行状态统一用 `bash scripts/onsite.sh series-status --series-id <batch_id> --once` 查询。真实启动要求干净且已提交的服务器 Git 工作树；Ctrl-C 只退出监视界面，不停后台批次。确证本项目 UE4 崩溃才退役该次未 finalize 资产并即时重试一次，再次崩溃列入同批 `missing_scenes.json` 供后续定向补采。实验、raw、双评分位置由 [`docs/ARTIFACT_LAYOUT.md`](../../docs/ARTIFACT_LAYOUT.md) 定义。
