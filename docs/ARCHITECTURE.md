# 当前架构

代码与训练数据的权威根目录是服务器 /data/onsite2026-track10-uniad。共享执行框架位于 src/onsite_common/，UniAD 模型适配位于 src/onsite_uniad/；src/onsite_vad/ 由队友维护。第三方官方代码和比赛评价器位于 third_party/，不在上游仓库直接修改。

## B 卷数据流

1. src/onsite_uniad/workflows/stage1/collection/collect.sh 向共享 closed-loop-series 传 stage1、B 卷、shadow、teacher_2s 和两个 worker。每条路线分配独立实验身份。
2. src/onsite_common/runtime/ 与 src/onsite_common/collection/ 管 CARLA、evaluator、种子、原始传感器和 episode finalize。Teacher 控制、候选与接管策略在 src/onsite_common/teacher/v4/，模型特有的影子适配在 src/onsite_uniad/collection/。控制器与官方评价器不由后训练改写。
3. 实验日志和 competition_v1 正式评分归 experiments/stage1/b/<batch>/<scene>/<id>/；完整采集 raw 归 data/raw/posttraining_v1/batches/stage1/b/<batch>/<scene>/episodes/<id>/。
4. src/onsite_common/posttraining/v1/pool.py 验证路线结果、原始清单、训练输入和来源权重，然后将有用的完整 episode 硬链接收入 data/posttraining/b/round-NN/。失败尝试只作为实验诊断，不默认入池。
5. src/onsite_common/posttraining/v1/data_preparation/ 和 src/onsite_uniad/training/posttraining_adapter.py 从缓存的原生规划特征与同帧 Teacher 六点控制命令生成训练样本。当前规划头训练器位于 src/onsite_common/posttraining/v1/trainer.py，入口为 scripts/onsite.sh posttraining。

一个轮次以输入学生权重为锚点。准备数据时，模仿使用截至该轮的全部验收样本，连续偏好只使用当前轮样本；每次准备生成冻结 manifest，后续收录不回写已准备的数据集。训练结果以原生完整权重写入本轮 checkpoints/，来源和输出哈希登记在运行记录。轮次目录的详细结构见 [资产目录](ARTIFACT_LAYOUT.md)，训练损失及限制见 [后训练流程](POSTTRAINING_PIPELINE_V1.md)。

每个后续轮次都必须先以上一轮选定的学生 checkpoint 创建新的 collection plan，再在 `train_seed` 重新 rollout 并采集新的 Teacher supervision。轮次级准入由 `scripts/posttraining/b2d220_dagger_round.py` 校验，逐 episode 准入仍由现有 pool 和独立 B2D220 gate 负责。旧轮次 raw、pool 和 dataset 保持只读。

## 共享边界

protocol/configs/ 只包含 project、collection、teacher、training、evaluation 五份职责配置。raw episode 只记录闭环事实；训练资格由所选训练适配器和本轮收录检查决定，不能从某个独立标签或 B2D 代理分推断。正式结论只使用 competition_v1；b2d_proxy 是诊断命名空间。Teacher 辅助闭环分与训练后纯学生分严格区分。

VAD 可以复用共享身份、原始数据格式、种子和评价接口，但不得假装已接入 UniAD 的原生规划头训练器。模型训练和控制的专有代码各留在自身模型包。当前只启用一个 Teacher v4 实现，历史教师源码与研究方案由 Git 保存，不在活动路径保留第二套入口。
