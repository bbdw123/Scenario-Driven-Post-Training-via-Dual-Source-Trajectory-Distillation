# 五份运行配置

protocol/configs/ 只保存 project.yaml、collection.yaml、teacher.yaml、training.yaml 和 evaluation.yaml。ProjectConfig 一次读取并校验；单条路线、单次实验不另建配置文件。每次运行记录最终参数、五份配置的路径与 SHA-256、代码和权重身份。

- project.yaml：项目 seed、模型与路线资产来源
- collection.yaml：CARLA 资源、采集频率、早停与存储要求
- teacher.yaml：当前 teacher_v4_multimodal 的版本选择和参数
- training.yaml：B 卷轮次规划头训练的数据、模仿、偏好、优化器与设备
- evaluation.yaml：competition_v1 正式评分及 b2d_proxy 诊断命名空间

当前训练只通过 scripts/onsite.sh posttraining 按轮次收录、准备和训练；每次 dataset manifest 冻结其数据来源。历史 replay、自蒸馏和 alpha/beta 参数不在 training.yaml。protocol/manifests/policies/continual_posttraining_protocol_v1.yaml 是仍被独立 checkpoint 晋级审计读取的旧冻结证据，不是当前训练数据选择或优化配置；不可拿其中的 replay 比例指导当前训练。更换这项晋级审计规则须另行验证，不能在采集或训练中隐式绕过。
