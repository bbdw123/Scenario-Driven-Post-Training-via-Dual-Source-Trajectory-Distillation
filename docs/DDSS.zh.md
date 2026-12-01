# DDSS（Dual-Distillation Subset Selection）

DDSS 在原生准入与清洗之后，从教师纠正样本 C 和固定 M0 保持样本 R 中选择训练行。C 使用 TMCOSS 的离线适配，结合帧间差异与阈值化的 M0–教师轨迹误差。R 使用分层 k-center，标签沿用原生 M0 预测。算法与原论文的关系见 [TMCOSS 方法审查](DDSS_TMCOSS_METHOD_AUDIT.zh.md)。

## 使用

从仓库根目录调用。Python 环境需要 NumPy、SciPy（HiGHS）、PyArrow 和 PyYAML。配置见 [ddss.yaml](../protocol/configs/ddss.yaml)。

在可访问原始 episode 的原生环境，从已准备且有登记哈希的 UniAD 数据集导出。变量由实际训练数据和权重清单提供。

~~~bash
python -m src.onsite_common.ddss.build_manifest \
  --model uniad --manifest "$NATIVE_MANIFEST" --manifest-sha "$NATIVE_MANIFEST_SHA" \
  --inventory protocol/manifests/inventory/b2d220/b2d220_route_inventory_v1.json \
  --m0-sha "$M0_SHA" --output "$DDSS_INPUT"
python -m src.onsite_common.ddss.run_selection \
  --config protocol/configs/ddss.yaml --model uniad --round 1 \
  --input "$DDSS_INPUT" --experiment E1 --output "$DDSS_OUTPUT"
~~~

VAD 的 M0 纠正数据投影目前支持已核验的 19832 原生 v4 归档。索引生成方式相同。

~~~bash
python -m src.onsite_common.ddss.build_manifest \
  --model vad --vad-archive "$VAD_19832_ARCHIVE" --archive-sha "$ARCHIVE_SHA" \
  --manifest-sha "$NATIVE_MANIFEST_SHA" \
  --inventory protocol/manifests/inventory/b2d220/b2d220_route_inventory_v1.json \
  --m0-sha "$M0_SHA" --output "$DDSS_INPUT"
python -m src.onsite_common.ddss.run_selection \
  --config protocol/configs/ddss.yaml --model vad --round 1 \
  --input "$DDSS_INPUT" --experiment E2 --output "$DDSS_OUTPUT"
~~~

每次筛选使用新的输出目录。输出包含 `selection.json`、C/R 样本索引 CSV 和覆盖、耗时及求解状态报告。固定预算向下取整。`native_upper` 模式允许实际保留数低于上限。可以用 `--method random`、`--method loss`、`--method diversity` 运行同预算对照。若数据缺少有效 R 样本，则请求压缩 R 的实验会返回缺证原因。不同于已验证的 M0 采集权重时，投影会拒绝评分。混合检查点数据需要另行验证的同帧 M0 回放。

## 原生训练适配

`training_bridge.py` 是可选入口。在完整原生项目及对应环境中运行，先用 `--check-only` 核对样本哈希和行索引，再按已有训练规程选择独立运行 ID。

~~~bash
python /path/to/src/onsite_common/ddss/training_bridge.py \
  --project-root "$NATIVE_PROJECT" --model uniad --selection "$DDSS_OUTPUT/selection.json" \
  --check-only -- --mode train --round-index 1 --dataset-id "$DATASET_ID" \
  --checkpoint "$M0_CHECKPOINT" --run-id "$CHECK_ID" --device cpu --epochs 1
~~~

完整原生运行环境须提供对应模型训练入口、实验身份与随机种子模块、外部模型依赖和冻结数据。本仓库是框架源码快照。VAD 19832 已通过归档原生数组合同和索引对齐验证，专用规划缓存及累计视图需要另行绑定。关闭 DDSS 时直接调用原训练入口。E0 全量模式保留父数据原顺序、标签、规划输入和训练配置。

~~~bash
python -m unittest discover -s tests/ddss -v
~~~
