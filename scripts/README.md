# 通用脚本入口

`scripts/` 只保存两个模型共用的入口与 CARLA/比赛环境准备步骤。采集、训练、评价、种子和实验身份实现位于 `src/onsite_common/`；UniAD 专属 shell 入口和执行器与对应 Python 模块放在 `src/onsite_uniad/`，未来 VAD 以同一规则放在 `src/onsite_vad/`。不得再在 `scripts/` 建 `uniad/`、`vad/` 子树，也不按路线或实验复制脚本。

- `onsite.sh`：唯一共享 Python CLI；`stage.sh`：显式模型与阶段选择。
- `carla_runtime.sh`：项目隔离的无头 CARLA 启停、双端口和进程身份。
- `workflows/collection/collect.sh`：共享连续批次入口；必须传 `--model --stage --source --drive-mode`，余下设置通过参数传递。
- `workflows/prepare/02_resource.sh`、`workflows/stage1/01_audit.sh`：共享资源与原始采集审计入口。
- `setup/`：一次性 CARLA/UE/比赛资产准备，不参加日常模型采集与训练。CMake/CARLA 构建脚本可用 `ONSITE_BUILD_ENV_NAME` 选择本项目 `env/` 内的命名环境；省略时沿用当前已验证的 `uniad-py38`，不得指向项目外环境。

UniAD Stage-1 默认 27 类训练池、shadow+raw 的一行入口：

```bash
bash src/onsite_uniad/workflows/stage1/collection/collect.sh
```

公共入口可用于显式来源/模式的预检：

```bash
bash scripts/workflows/collection/collect.sh --model uniad --stage validation --source a --route-id 6502 --drive-mode uniad --dry-run
```

当前 VAD runner 未注册，公共入口明确拒绝 `--model vad`，不能借 UniAD 控制/权重冒充 VAD。UniAD native 预检、派生、parity、训练和官方 FP32 恢复入口分别在 `src/onsite_uniad/workflows/`、`src/onsite_uniad/runtime/variants/`。这些 shell 只转发参数；相应 Python 类是唯一业务实现。资产语义见 [`docs/ARTIFACT_LAYOUT.md`](../docs/ARTIFACT_LAYOUT.md)，共享 workflow 见 [`workflows/README.md`](workflows/README.md)。进展只追加到 `docs/PROGRESS.md`。
