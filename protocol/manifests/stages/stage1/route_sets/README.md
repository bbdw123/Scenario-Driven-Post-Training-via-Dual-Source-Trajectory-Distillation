# Stage-1 命名路线池

本目录保存**固定路线清单数据**，不是逐实验 YAML 参数。选择只通过 `--route-pool`；公共 `route_pools.load()` 每次核源文件内容与 manifest，记录清单 SHA 和划分。任何池的 `frozen_holdout` 永远不进 train、active-search 或 Teacher selection。

| 名称 | 文件 | 模型先验 | train_seed / validation / holdout | 当前用途 |
| --- | --- | --- | ---: | --- |
| `uniad_27_train` | `uniad_stage1_route_set_v1.json` | 公开旧协议 Tier A 27 类 | 81 / 27 / 27 | `capture_allowed=true, training_allowed=false`；UniAD shadow 默认采集路线先验，当前 M0 failure/Teacher label 尚需真实门 |
| `vad_failure_prior` | `vad_stage1_route_set_v1.json` | VAD 独立 family prior 5 类 | 15 / 5 / 5 | `capture_allowed=false, training_allowed=false`，只供诊断/规划；VAD 闭环 adapter 尚待接入 |

两池都从既有 B2D220 固定 3/1/1 inventory 读取 route ID/Town/family。UniAD 池额外固定公开失效优先表与旧 UniAD 逐路线证据哈希；VAD 池固定 `families/vad_stage1_family_set_v1.json` 与 inventory 哈希。新 VAD 已验证失败集或未来新池应由队友更新来源文件、生成独立版本化 route set、做交叉审查；不直接编辑本次请求的路线顺序，也不把候选 family 当训练资格。可用 `bash src/onsite_uniad/workflows/stage1/collection/collect.sh --route-pool <名称> --drive-mode uniad|teacher --no-collect-data --dry-run` 审核路线与 source SHA；更换池不等于更换控车模型。
