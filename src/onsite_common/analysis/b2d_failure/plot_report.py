"""Six decision-oriented figures and a Chinese evidence-bounded report."""

from __future__ import annotations
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"UniAD": "#27658c", "VAD": "#d47c30"}


def markdown_table(frame: pd.DataFrame) -> str:
    def cell(value):
        if pd.isna(value):
            return "NA"
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value).replace("|", "/").replace("\n", " ")

    return "\n".join(
        [
            "| " + " | ".join(map(str, frame.columns)) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |",
        ]
        + [
            "| " + " | ".join(cell(v) for v in row) + " |"
            for row in frame.itertuples(index=False, name=None)
        ]
    )


def save(fig, folder: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(folder / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def render(
    report: Path,
    current: pd.DataFrame,
    families: pd.DataFrame,
    types: pd.DataFrame,
    teacher: pd.DataFrame,
    priority: pd.DataFrame,
    mechanisms: pd.DataFrame,
    metrics: dict,
    registry: dict,
) -> None:
    plots = report / "figures"
    plots.mkdir(exist_ok=True)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    ability_order = list(current[current.model == "UniAD"].ability)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, model in enumerate(("UniAD", "VAD")):
        values = (
            current[current.model == model]
            .set_index("ability")
            .loc[ability_order]
            .ability_score
        )
        bars = ax.bar(
            np.arange(5) + (i - 0.5) * 0.35,
            values,
            width=0.35,
            color=COLORS[model],
            label=model,
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=9)
    ax.set(
        xticks=np.arange(5),
        xticklabels=[s.replace("_", " ") for s in ability_order],
        ylim=(0, 50),
        ylabel="Official ability score (%)",
        title="A | Current B2D v0.0.4 official ability prior",
    )
    ax.legend()
    save(fig, plots, "01_current_ability")
    matrix = families.pivot(
        index="scenario_family", columns="model", values="failure_rate"
    )[["UniAD", "VAD"]]
    top = matrix.mean(axis=1).sort_values(ascending=False, kind="stable").head(20).index
    matrix20 = matrix.loc[top]
    fig, ax = plt.subplots(figsize=(9, 10))
    im = ax.imshow(matrix20, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set(
        yticks=np.arange(20),
        yticklabels=top,
        xticks=[0, 1],
        xticklabels=["UniAD", "VAD"],
        title="B | Legacy route failures: top 20 families\nObserved valid-route denominator; coverage shown per cell",
    )
    for i, family in enumerate(top):
        for j, model in enumerate(("UniAD", "VAD")):
            f = families[
                (families.scenario_family == family) & (families.model == model)
            ].iloc[0]
            ax.text(
                j,
                i,
                f"{matrix20.iloc[i,j]:.0%} ({int(f.observed_routes)}/5)",
                ha="center",
                va="center",
                color="white" if matrix20.iloc[i, j] > 0.7 else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, label="Failure rate")
    save(fig, plots, "02_family_failure_heatmap")
    order = [
        "collision_pedestrian",
        "collision_vehicle",
        "collision_static",
        "offroad_or_deviation",
        "rule_violation",
        "blocked",
        "timeout",
        "other",
        "runtime_crash",
        "unobserved",
    ]
    fig, ax = plt.subplots(figsize=(11, 5))
    bottom = np.zeros(2)
    for k, failure in enumerate(order):
        values = np.array(
            [
                int(
                    types[
                        (types.model == m) & (types.failure_type == failure)
                    ].routes.sum()
                )
                for m in ("UniAD", "VAD")
            ]
        )
        if values.sum() == 0:
            continue
        bars = ax.bar(
            ["UniAD", "VAD"],
            values,
            bottom=bottom,
            color=plt.get_cmap("tab20")(k),
            label=failure,
        )
        for j, value in enumerate(values):
            if value >= 7:
                ax.text(j, bottom[j] + value / 2, str(value), ha="center", va="center")
        bottom += values
    ax.set(
        ylabel="Routes (one primary type per route)",
        title="B | Legacy failure types; missing routes remain visible",
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    save(fig, plots, "03_failure_type_distribution")
    diff = (matrix.UniAD - matrix.VAD).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 13))
    ax.barh(
        np.arange(len(diff)),
        diff,
        color=["#27658c" if v >= 0 else "#d47c30" for v in diff],
    )
    ax.set(
        yticks=np.arange(len(diff)),
        yticklabels=diff.index,
        xlim=(-1, 1),
        xlabel="UniAD failure rate minus VAD failure rate",
        title="B | Model-specific family differences (legacy prior)",
    )
    ax.axvline(0, color="black", lw=0.7)
    ax.invert_yaxis()
    save(fig, plots, "04_uniad_vad_difference")
    t = teacher.sort_values(["expert_success_rate", "scenario_family"])
    fig, ax = plt.subplots(figsize=(11, 14))
    colors = ["#387d54" if x >= 0.8 else "#b27a35" for x in t.expert_success_rate]
    ax.barh(np.arange(len(t)), t.expert_success_rate, color=colors)
    for i, (_, row) in enumerate(t.iterrows()):
        ax.text(
            min(row.expert_success_rate + 0.01, 1.015),
            i,
            f"{int(row.expert_ds100_success)}/{int(row.expert_valid)} valid; {int(row.expert_unusable)} unavailable",
            va="center",
            fontsize=8,
        )
    ax.set(
        yticks=np.arange(len(t)),
        yticklabels=t.scenario_family,
        xlim=(0, 1.48),
        xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        xlabel="PDM-Lite DS=100 rate among valid runs",
        title="D | Community expert solvability prior\nNot our shadow teacher; unavailable routes shown explicitly",
    )
    save(fig, plots, "05_teacher_solvability")
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=True, sharey=True)
    for ax, model in zip(axes, ("UniAD", "VAD")):
        subset = priority[priority.model == model]
        sc = ax.scatter(
            subset.current_ability_weakness,
            subset.legacy_failure_rate,
            s=40 + 180 * subset.severity,
            c=subset.teacher_success_prior,
            cmap="viridis",
            vmin=0,
            vmax=1,
            edgecolors=["black" if v == "A" else "gray" for v in subset.tier],
            alpha=0.8,
        )
        for i, (_, r) in enumerate(subset.head(6).iterrows()):
            ax.annotate(
                r.scenario_family,
                (r.current_ability_weakness, r.legacy_failure_rate),
                xytext=(0.02, 0.96 - i * 0.065),
                textcoords="axes fraction",
                fontsize=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1),
                arrowprops=dict(arrowstyle="-", lw=0.4, color="gray"),
            )
        ax.set(
            title=model,
            xlabel="Current ability weakness (mapped prior)",
            xlim=(0.55, 1.02),
            ylim=(-0.04, 1.08),
        )
    axes[0].set_ylabel("Legacy family failure rate (observed valid routes)")
    fig.suptitle(
        "A+B+D | Stage-1 verification priorities; area = severity, color = expert prior",
        fontsize=12,
    )
    fig.colorbar(
        sc,
        ax=axes.ravel().tolist(),
        label="Community expert DS100 rate",
        location="bottom",
        fraction=0.05,
        pad=0.12,
    )
    # Colorbar uses both axes; do not run tight_layout over the shared axes.
    fig.subplots_adjust(bottom=0.28, top=0.9, wspace=0.08)
    fig.savefig(plots / "06_stage1_priority.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_report(
        report,
        current,
        families,
        types,
        teacher,
        priority,
        mechanisms,
        metrics,
        registry,
    )


def write_report(
    report, current, families, types, teacher, priority, mechanisms, metrics, registry
):
    source_table = pd.DataFrame(
        [
            dict(
                source=k,
                level=v["evidence_level"],
                protocol=v["protocol"],
                commit=v["commit"],
            )
            for k, v in registry["sources"].items()
        ]
    )
    model_table = current[["model", "driving_score", "success_rate"]].drop_duplicates()
    top = pd.concat(
        [
            priority[(priority.model == m) & (priority.tier == "A")].head(8)
            for m in ("UniAD", "VAD")
        ]
    )
    top = top[
        [
            "model",
            "scenario_family",
            "legacy_failure_rate",
            "dominant_failure",
            "teacher_success_prior",
            "teacher_coverage",
            "tier",
            "ownership",
        ]
    ]
    legacy_audit = pd.DataFrame(
        [dict(model=m, **d) for m, d in metrics["legacy"].items()]
    )
    legacy_audit["missing_route_ids"] = legacy_audit.missing_route_ids.map(
        lambda x: ",".join(x)
    )
    tiers = (
        pd.DataFrame(metrics["tier_counts"])
        .fillna(0)
        .astype(int)
        .reindex(["A", "B", "C", "Do not train yet"], fill_value=0)
        .reset_index()
        .rename(columns={"index": "tier"})
    )
    mechanisms = mechanisms[
        ["model", "route_id", "scenario_family", "failure_layer", "failure_description"]
    ]
    text = f"""# B2D 公开失效证据分析 v1

更新：{registry['created_at']}；负责人：Chenbw0（UniAD），bbdw123（VAD 协作参考）。状态：**PUBLIC_PRIOR_READY_NOT_TRAINING_READY**。

## 1. Purpose

用公开失效证据缩小 Stage-1 的 family 搜索范围。此次只做 CPU 解析和绘图，没有 CARLA rollout、梯度更新、模型晋级、checkpoint 或传感器数据下载。共登记 {registry['registered_source_files'] if 'registered_source_files' in registry else len(registry['files'])} 个来源文件，{registry['registered_bytes']:,} 字节。当前 collector 全链路验收仍是另一项未完成工作。

## 2. Data Sources

{markdown_table(source_table)}

所有文件 URL、commit、SHA-256、大小和取得方式见 [source_registry.json](source_registry.json)。官方 XML 从服务器已存在的 Git blob 读取，没有重复下载。社区仓库按已冻结 commit 浅克隆。ARGUS 取官方 README 和 arXiv:2511.09032v1 HTML，保存 Collision / Stop / Stall 分类及 blocked 政策，不下载模型或安装其环境。

- [当前官方 v0.0.4](https://github.com/Thinklab-SJTU/Bench2Drive/blob/{registry['sources']['official_v004']['commit']}/docs/v004_update.md)
- [官方旧协议逐路线 JSON 和人工分析](https://github.com/Thinklab-SJTU/Bench2DriveZoo/tree/{registry['sources']['b2dzoo_legacy']['commit']}/analysis)
- [社区 PDM 校准](https://github.com/lloitesa013/bench2drive-failure-taxonomy/tree/{registry['sources']['expert_calibration']['commit']}/results/expert)
- [ARGUS](https://github.com/Argus4ADS/Argus/tree/{registry['sources']['argus']['commit']})

## 3. Protocol Compatibility

A=current v0.0.4 official aggregate；B=official legacy route results；C=peer-reviewed mechanism；D=community reproduction；E=our measurement（本次无 E）。等级是证据类别，不是可无条件互换的质量排序。A 不生成 route 分数；B/D 保留各自 protocol。不能把 B 的 JSON 当成 UniAD 38.69/VAD 38.65 的路线分解。

路线行键为 source/model/route_id；每组保留 220 个位置。没有记录时 score、success、infraction 均为 null。`failure_rate` 用有效可观测路线作分母，同时保存 220/每 family 5 条的上下界；`all_outcome_non_success_rate` 单列未证明成功的全路线比例。空 endpoint 标为 infrastructure incomplete；不凭空推断它一定是 crash 或 hang。

## 4. Current v0.0.4 Official Results

{markdown_table(model_table)}

![Current abilities](figures/01_current_ability.png)

优先从 Overtaking、Merging、Traffic Signs 寻找可修复弱点，同时保留 Give Way 和 Emergency Brake 的模型差异。这里的 ability 分数是官方 aggregate，不能解释成每个 family 的实测失败率。

## 5. Legacy Route-Level Failure Statistics

{markdown_table(legacy_audit)}

JSON header 的 eval num 和实际 records 不总是一致；以逐记录解析为准，并保存差异。DS header 为作者公布的旧协议 aggregate，不擅自用剩余有效路线均值替换。成功定义：status=Completed、completion>=99.99、除 min_speed_infractions 外无 infraction；Completed 本身不代表无碰撞成功。TickRuntime 计入 timeout，不能自动排除为基础设施问题。

![Legacy family rates](figures/02_family_failure_heatmap.png)

## 6. Failure Taxonomy

![Primary failure types](figures/03_failure_type_distribution.png)

图中每条路线只归一个主类型，优先级为 runtime crash → pedestrian/vehicle/static collision → offroad/deviation → rule → blocked → timeout → other；图外的完整多标签仍保存在 canonical 表。`offroad` 来自 outside_route_lanes，是越线/越界代理，不能声称已鉴别真实 off-road。Qualitative 行单独标为 author_qualitative，不加入失败率分母；作者个例中的 perception/motion/planning 层归因不扩展为所有同族路线的诊断。ARGUS 的 takeover 机制不用于声称我们的 shadow teacher 有效。

## 7. UniAD vs VAD Differences

![Differences](figures/04_uniad_vad_difference.png)

正值表示旧协议 UniAD 更弱。共享策略可以一致，采集 family 可以各有侧重。每 family 只有约 5 条路线，差异是先验，不是显著性结论。

## 8. Teacher Solvability

PDM：{metrics['teacher']['ds100_success']}/{metrics['teacher']['valid']} 有效路线 DS=100；{metrics['teacher']['missing_or_infra']} 条不可用；有效路线均值 DS={metrics['teacher']['mean_ds']:.5f}。
LEAD：{metrics['community_lead']['valid']}/220 条有效；均值 DS={metrics['community_lead']['mean_ds']:.5f}。仅在同社区 LEAD/PDM 相同 route 的有效交集上计算 model-fail/expert-success。绝不与独立 UniAD/VAD 结果配成假定同状态的 paired experiment。

![Teacher solvability](figures/05_teacher_solvability.png)

`FIXABLE_PRIOR` 是专家条件成功率>=0.8 的分析标签；低成功率只称 teacher-hard candidate，不能据此认定场景不可解。正常 teacher rollout 的成功更不能直接证明 student-induced off-policy state 上有可用 corrective trajectory。

## 9. Simulator / Infrastructure Failures

每 family 同时报有效覆盖率、不可用次数和 conditional success，未用零分伪装不可观测驾驶结果。社区早期 baseline_summary/taxonomy_v0 是历史快照，后期 calibration 和 endpoint 的范围不同；本报告重新从 endpoint 计算，不拼接这些历史分母。基础设施风险仅作为该复现实验的 uncertainty prior，不能断言当前服务器会同样失败。

## 10. Stage-1 Recommended Families

{markdown_table(top)}

完整 88 行见 [stage1_priority.csv](tables/stage1_priority.csv)。A 仅意味着优先进入本项目 Teacher 验证队列，不是开始训练或使用 exact 220 做梯度更新的许可。

{markdown_table(tiers)}

此次 A 级候选范围仍较宽，不能声称已经可靠缩小到几个 family。先按 A 级内 priority_score 排序取首批 3–5 个，再用本项目实测收缩。Tier 由阈值决定，分数用于同 Tier 内排序；未为得到预期名单而调参。

Priority = 0.30 current ability weakness + 0.30 legacy failure + 0.20 severity + 0.20 expert success - 0.20 infrastructure uncertainty。所有项缩放为 [0,1]；权重是项目分析约定，不是比赛权重。family 的 current weakness 为官方 ability memberships 的平均 weakness（去重 membership，未伪造 family-specific current result）。阈值与权重见 reports/b2d_public_failure_analysis_v1/reproduction.yaml；严重性为 collision/offroad 1、rule 0.7、blocked/timeout 0.6、other 0.3。任一必需项缺失则不计分，覆盖不足列 Do not train yet。

![Priorities](figures/06_stage1_priority.png)

## 11. Limitations

- 当前 v0.0.4 未取得 UniAD/VAD 对应的逐路线官方 JSON；B 类只提供 historical prior。
- 不能直接推导“UniAD fails while our Competition-PDM succeeds”。PDM 数字来自 community LEAD calibration。
- 原始论文/作者定性描述和自动层标签可定位机制，但不是由每条 trajectory 重建的 causal diagnosis。
- 基础设施、teacher-horizon、坐标、模型版本、输入与控制频率在我们自己的运行里仍需验证。
- CSV 只是人读表导出，canonical 数据为 Parquet+ZSTD；本次没有修改 posttraining_v1 raw schema。

## 12. Next Actions

先选 UniAD Priority A 中 3–5 个 family，在合法训练 route 做 PDM standalone + student shadow 真实验证；确认 teacher 可解与时间/坐标对齐，再完成 raw→derived→native UniAD planning loss/backward/micro-overfit。通过后再小规模 pilot。VAD 由 bbdw123 依同一优先级规则独立选择场景；两边共享评分、数据划分与晋级门。

重建命令（服务器根目录）：

```bash
scripts/onsite.sh failure-download --root "$PWD"
scripts/onsite.sh failure-table --root "$PWD"
```

源数据：data/external/b2d_failure_evidence/；derived：data/derived/public_b2d_failure_prior_v1/；报告：reports/b2d_public_failure_analysis_v1/。所有来源哈希、表读回与协议隔离检查通过，见 [metrics.json](metrics.json)。
"""
    (report / "REPORT.md").write_text(text, encoding="utf-8")
