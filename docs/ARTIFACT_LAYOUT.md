# 服务器资产目录契约

项目根：/data/onsite2026-track10-uniad。以下路径由运行组件建立；不要手工创建空实验冒充已完成运行。原始数据、模型权重和实验日志留服务器，不提交 Git。

~~~text
src/                                   当前共享与模型专有代码
protocol/configs/                      五份职责配置
protocol/schemas/                      原始数据格式
third_party/                           官方、上游与外部依赖
experiments/stage1/b/<batch>/<scene>/<id>/
  runtime/  results/  report/  logs/    单次闭环、正式评分与应用证据
data/raw/posttraining_v1/batches/stage1/b/<batch>/<scene>/episodes/<id>/
                                       采集器封存的不可变完整 episode
data/posttraining/b/round-NN/
  source.pth                           本轮输入学生完整权重
  pool.json                            本轮验收清单、来源与 SHA-256
  episodes/<episode_id>/               已收录的完整 raw 硬链接
  datasets/<dataset_id>/               样本、索引、冻结 pool 快照、manifest
  checkpoints/<run_id>/                本轮输出完整权重
data/external/onsite/b/m0-optimized-20260925/
                                       用户提供的二十场景 M0 正式评分
weights/models/                        外部预训练权重
weights/checkpoints/                   公共 checkpoint registry
state/                                 可重建缓存、锁及批次状态
~~~

一次采集有唯一 batch ID；每条场景运行有独立 experiment ID。完整 raw 原件由 collector 路径和原 manifest 决定，不以场景名猜测。收录训练池前，必须核对原件、训练监督、来源 checkpoint 与已评分路线。收录使用同一文件系统的硬链接，不重复占大文件空间；原件和本轮 pool 都不可覆盖。pool.json 记录原始实验、原 raw、正式评分路径和 SHA-256。每个准备好的 dataset 复制当时的 pool 快照；后续入池产生新 dataset ID，不改旧快照。

只有训练数据与权重按学生轮次归档。闭环日志和两张评分卡仍属于 experiments，pool 通过路径及哈希引用。Teacher 辅助采集分不能当作纯学生分，B2D 代理分不能代替 OnSite competition_v1。M0 外部评分归档中的 checkpoint 身份由用户确认，不能凭空补写权重 SHA。

采集器和 evaluator 仍支持其类型化 source 参数，但当前训练池只接受 B 卷。旧 B2D raw、过期派生集和废弃权重已退出活动服务器目录；历史路径仅能从 Git 的旧提交查看。当前仍保留的 raw 不允许原地改写；有问题的采集重跑分配新身份，验收失败不得混入轮次目录。目录清理必须先核实无活跃任务及保留资产引用。

代码只能推送选手仓库 Chenbw0/onsite-2026-10 的 origin；官方 upstream 只读。
