# B 卷 UniAD 双 worker 采集

当前入口使用唯一共享采集器：

~~~bash
bash src/onsite_uniad/workflows/stage1/collection/collect.sh \
  --route-id 6601 --route-id 6605 --series-id b-ROUND-BATCH
~~~

默认参数为 stage1、source=b、drive-mode=shadow、takeover-mode=teacher_2s、workers=2，因此默认入口是带 Teacher 接管的影子采集并写入 raw。显式指定控制模式时，入口会按模式给出安全默认值：shadow 默认 teacher_2s，uniad 和 teacher 默认 off。纯学生采集必须显式打开数据写入，例如：

~~~bash
bash src/onsite_uniad/workflows/stage1/collection/collect.sh \
  --drive-mode uniad --takeover-mode off --collect-data \
  --capture-profile planner_replay --episode-role anchor \
  --route-id 6614 --route-id 6616 --series-id b-m0-anchor-ROUND
~~~

采集频率不由这个入口改变：运行时传感器保持 20 Hz，重型规划缓存按既有配置保持 10 Hz。route ID 必须显式给出，每次建议两条。先加 --dry-run 检查冻结请求；正式执行时不要带 --dry-run。

恢复同一批次时保留路线和参数，增加 --resume。查看状态用 scripts/onsite.sh series-status；停止当前拥有的批次用本目录 stop.sh。正式评分、原始 episode 和训练池是不同资产：采集完成后逐条审计，再用 scripts/onsite.sh posttraining --mode pool-add --round-index N --episode PATH 收录。详见 docs/POSTTRAINING_PIPELINE_V1.md。
