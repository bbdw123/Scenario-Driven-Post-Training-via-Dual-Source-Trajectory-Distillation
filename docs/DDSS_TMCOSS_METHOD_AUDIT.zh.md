# TMCOSS 方法审查

## 论文与源码

Soumi Das、Harikrishna Patibandla、Suparna Bhattacharya、Kshounis Bera、Niloy Ganguly、Sourangshu Bhattacharya，*TMCOSS: Thresholded Multi-Criteria Online Subset Selection for Data-Efficient Autonomous Driving*，ICCV 2021，CVF PDF 页码 6341–6350，DOI `10.1109/ICCV48922.2021.00628`。核对 PDF 第 3、5 页（论文页码 6343、6345），重点为 §2.1 与 §2.4 的公式 (3)。[CVF 论文 PDF](https://openaccess.thecvf.com/content/ICCV2021/papers/Das_TMCOSS_Thresholded_Multi-Criteria_Online_Subset_Selection_for_Data-Efficient_Autonomous_Driving_ICCV_2021_paper.pdf) · [DOI](https://doi.org/10.1109/ICCV48922.2021.00628)

审查作者仓库 `SoumiDas/TMCOSS` 的 `main` 提交 `dabea7bcc0fbe6eb5efa2a49cd831ac715fdf0b5`。仓库元数据的 `license` 字段为空，提交文件树未发现 LICENSE 或等效许可文件。工程实现依照发表公式独立编写，源码用于核验实现差异。 [作者仓库固定提交](https://github.com/SoumiDas/TMCOSS/tree/dabea7bcc0fbe6eb5efa2a49cd831ac715fdf0b5)

## 原论文定义

- 每一轮的来样批次为 $X_{t+1}$，累积历史样本为 $C_t$，上一轮保留的代表集 $R_t$ 是 $C_t$ 的子集。每个来样既可以由旧代表集中的样本表示，也可由同批来样中的样本表示。下一轮的模型和评分会基于更新后的代表集。
- $z^o_{ij}$ 和 $z^n_{ij}$ 分别是来样 $i$ 分配给旧样本或新样本 $j$ 的松弛关系变量。每个 $z$ 处于 $[0,1]$，每个来样所在行的新、旧赋值总和为 1。
- $d^o_{ij}$ 与 $d^n_{ij}$ 是两对来源不同的成对差异。总体差异为 $D=\sum z^o_{ij}d^o_{ij}+\sum z^n_{ij}d^n_{ij}$。
- 单点 $L_j$ 是现有模型样本损失。令 $s_j=\sum_i z_{ij}$，$S(s_j)=\min(1,s_j/\epsilon)$。该凹函数使代表样本的单点评分贡献最多为 $L_j$，避免被反复分配时线性放大。论文举例使用 $\epsilon=0.9$。
- 公式 (3) 的优化目标为 $\rho D-(1-\rho)\big(\sum_j L^o_jS(s^o_j)+\sum_j L^n_jS(s^n_j)\big)$。其约束额外包含 $\sum_j\lVert z^n_{\cdot j}\rVert_p\le\text{frac}\,|X_{t+1}|$，约束对象只有新代表。论文保留一般的 $p$，连续上限无法直接确定离散代表的精确数目。

## 作者仓库中的对应关系

| 文件 | 核验结果 |
|---|---|
| [feature_compute.py](https://github.com/SoumiDas/TMCOSS/blob/dabea7bcc0fbe6eb5efa2a49cd831ac715fdf0b5/feature_compute.py) | 读取外部 VGG19-BN 权重，提取池化视觉特征 |
| [neighbours.py](https://github.com/SoumiDas/TMCOSS/blob/dabea7bcc0fbe6eb5efa2a49cd831ac715fdf0b5/neighbours.py)、[fix_nb.py](https://github.com/SoumiDas/TMCOSS/blob/dabea7bcc0fbe6eb5efa2a49cd831ac715fdf0b5/fix_nb.py) | FAISS 产品量化索引搜索特征近邻，再把索引转回图像标识 |
| [sift_compute.py](https://github.com/SoumiDas/TMCOSS/blob/dabea7bcc0fbe6eb5efa2a49cd831ac715fdf0b5/sift_compute.py) | 函数名为 `sift_dissim`，实际使用 ORB 和 Hamming 交叉匹配。差异为 1 减去距离小于 50 的匹配占比，代码在无匹配时返回 0。分别缓存来样–旧样本及来样–来样差异 |
| [subset_find.py](https://github.com/SoumiDas/TMCOSS/blob/dabea7bcc0fbe6eb5efa2a49cd831ac715fdf0b5/subset_find.py) | `Zo`、`Zn` 为两个连续矩阵，行和约束、分列阈值化损失奖励及组范数约束交给 CVXPY。为两个来源分别按矩阵或集合大小归一化，损失做 sigmoid。源码的新–新矩阵循环从对角起填上三角，零初始化的下三角保持原值 |
| [sample/sample_subset.py](https://github.com/SoumiDas/TMCOSS/blob/dabea7bcc0fbe6eb5efa2a49cd831ac715fdf0b5/sample/sample_subset.py) | 模型损失来自示例外部 JSON，包括分桶加权的相对角度损失和其他损失。示例依赖另行提供的相似度数据，与现有项目的六点轨迹标签不同 |

两份求解脚本都设 $\rho=0.5$、$\epsilon=0.9$、`fraction=0.2`，采用 $p=1$、200 来样一批。优先尝试 CVXPY 默认求解器，异常时回退至 SCS。读取新样本的列和后，保留四舍五入到一位小数达到 $0.9$ 的条目。原作 README 列出 Python、NumPy、OpenCV、CVXPY、FAISS、PyTorch、scikit-learn、Matplotlib，源码还引用 scikit-image、pandas，审查提交没有锁定依赖版本。[作者仓库 README](https://github.com/SoumiDas/TMCOSS/blob/dabea7bcc0fbe6eb5efa2a49cd831ac715fdf0b5/README.md)

脚本里的 $p=1$ 约束上限等价于全部新代表拥有的分配质量。全为来样且每行和为 1 时，该总和恒等于来样数，`frac<1` 会使问题不可行。作者脚本的旧代表可以承接剩余的分配质量。这个区别影响离线纠正池的可行性。

## 本项目的 `offline_adapted`

- 来样为已经通过原流程清洗的有效纠正目标帧，以真实 M0 与教师的同帧六点误差作为 $L_j$。按照训练样本中的正损失上中位数 $s$，将损失转换为 $L_j/(L_j+s)$。零损失保留为零。距离来自训练域场景特征，采用配置指定的欧氏、平方欧氏或余弦距离。每批按自身最大距离归一化，全零距离矩阵保持为零。余弦距离中，两个零向量之间定义为 0，单边零向量为 1。
- 默认依据论文公式 (3) 取 $p=\infty$。对每个新代表引入 $y_j\in[0,1]$，并约束 $z_{ij}\le y_j$、$\sum_j y_j\le B$。对每个代表引入 $u_j\in[0,1]$，约束 $\epsilon u_j\le \sum_i z_{ij}$。由于 $L_j\ge0$，LP 与阈值奖励的最优目标等价。用 SciPy HiGHS 解稀疏约束 LP，距离矩阵在各批内部为密集存储。表示关系只进入选样证据。
- `native_upper` 使用 $B=\text{frac}\,n$。只从连续列和达到阈值的样本取子集，超出离散上限时按连续信号截断。结果可低于预算。API 可额外提供已有代表及损失，再选 $p=1$ 验证脚本的预算范数含义。此入口仍为离线筛选，保留独立的原论文和作者脚本差异。
- `fixed` 使用 $B=\lfloor\text{Decimal}(\text{frac})\,n\rfloor$。连续求解后按照阈值达标、列和、列范数及点分数进行稳定排序。根据配置先满足场景最低覆盖，再在片段或时间桶上限范围内补足预算。报告分别记录连续 LP 上限、连续列和、阈值候选数量及最终子集数量。在 $p=\infty$ 时，即使使用较小预算，也可能出现大量阈值候选。场景配额、片段上限和预算不相容时显式退出。
- 特征、损失、预算及随机种子确定后，用固定种子打散输入再划分为大小最多相差 1 的独立批次，批次 LP 预算之和等于全局连续上限。各批内可建立代表关系，大样本模式缺少跨批代表关系，因而是分块近似。离散预算和配额在全局校正，报告记录每批索引哈希。
- 距离矩阵构建前估算内存，超过 `max_memory` 即退出。估算覆盖批内矩阵、索引和求解空间预留。实测内存另记整个选择进程历史 RSS 峰值，包含 Python 和依赖加载，平台无法提供该值时记为缺失。求解器接收全流程剩余的时间限制，失败或超时直接终止。
- `online_native` 所需的逐轮代表集积累、在线再训练和重新评分未接入。原论文场景或驾驶效果不能从本项目的子集优化目标推导。

## 小规模数值验证

120 条人工构造向量用于验证求解器，特征为 $(\cos(x),\sin(x),x/20)$，损失为 $1+\cos(x)$，其中 $x=0,0.1,\ldots,11.9$。配置 `frac=0.3`、`batch_size=64`、`seed=17`。两个 $60\times60$ 距离矩阵各对应 3,720 个优化变量，全局 LP 上限 36，HiGHS 返回最优。连续解有 117 个达到阈值的候选，离散校正后保留 36 条。Windows 的 Anaconda 环境使用 NumPy 2.3.5、SciPy 1.16.3。一次运行记录的构造距离时间约 0.00006 秒，求解时间约 0.046 秒，整个选择约 0.048 秒，进程 RSS 峰值 90,312,704 字节，单批估算内存 1,443,840 字节。该结果为求解器的合成算例。

验证命令为 `python -B -m unittest discover -s tests/data_selection -p test_tmcoss.py -v`。
