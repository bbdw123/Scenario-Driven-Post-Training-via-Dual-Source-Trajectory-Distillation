# B2D220 UniAD 双 worker 采集

当前入口使用唯一共享采集器：

~~~bash
bash src/onsite_uniad/workflows/stage1/collection/collect.sh \
  --route-id 6601 --route-id 6605 --series-id b-ROUND-BATCH
~~~

默认参数沿用最终提交材料的 stage1、source=b、drive-mode=shadow、takeover-mode=teacher_2s、workers=2，采集 profile 为轻量 `compact`。B2D 0.0.4 路线通过显式 `--route-file` 和 XML SHA 绑定。需要精确 PlanningHead 原生输入时，才显式加入 `--capture-profile planner_replay`。保持池必须显式使用纯学生、M0 anchor 和 raw 采集，例如：

~~~bash
bash src/onsite_uniad/workflows/stage1/collection/collect.sh \
  --drive-mode uniad --takeover-mode off --collect-data \
  --capture-profile compact --episode-role anchor \
  --route-id 19359 --route-id 19186 --series-id b2d-m0-anchor-ROUND
~~~

采集频率不由这个入口改变：运行时传感器保持 20 Hz，重型规划缓存按既有配置保持 10 Hz。route ID 必须显式给出，每次建议两条。先加 --dry-run 检查冻结请求；正式执行时不要带 --dry-run。

恢复同一批次时保留路线和参数，增加 --resume。查看状态用 scripts/onsite.sh series-status；停止当前拥有的批次用本目录 stop.sh。正式评分、原始 episode 和训练池是不同资产：采集完成后逐条审计，再用 scripts/onsite.sh posttraining --mode pool-add --round-index N --episode PATH 收录。详见 docs/POSTTRAINING_PIPELINE_V1.md。
