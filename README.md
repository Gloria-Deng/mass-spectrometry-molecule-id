# CASMI 2026 串联质谱分子鉴定

输入是同一未知分子在不同采集条件下测得的一组串联质谱（MS/MS），程序为每个分子输出至多 25 个按置信度排序的 2D 化学结构（SMILES）。[Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) 使用 [MRR@25](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) 评分：正确结构出现在第 $r$ 位时得 $1/r$ 分，前 25 位均未命中得 0 分。

## 最终成绩与两份代表方案

本仓库聚焦展示两份最具代表性的核心方案——**最终入选并斩获银牌的提交方案**，以及**全账号私榜得分最高的极简共识方案**：

| 定位 | 方案名称（Kaggle Notebook） | 提交编号 | 公榜 MRR@25 | 私榜 MRR@25 | 最终结果 |
|---|---|---|---:|---:|---|
| **最终提交最好（银牌计分）** | [**CASMI26 f5 bonds - Version 1**](https://www.kaggle.com/code/gloriachen0816/casmi26-f5-bonds?scriptVersionId=382307380) | `59844288` | **0.533** | **0.387** | **第 231 / 7,425 名（Top 3.1%，银牌，↑431）** |
| **私榜最好（未入选）** | [**CASMI26 spectrum vote - Version 1**](https://www.kaggle.com/code/gloriachen0816/casmi26-spectrum-vote?scriptVersionId=381529959) | `59730006` | 0.529 | **0.392** | 账号 76 次提交中私榜最高分 |

> 注：私榜基于约 69% 测试数据计算（最终榜单以 Kaggle 官方复核为准）。两份方案均打破了“锁死公开十二模型 Rank-1”的保守策略（锁死 Rank-1 基线私榜仅 `0.370`），分别通过**多重物理门控联合裁决**与**低方差全列表平滑投票**在私榜取得 `+0.017` 至 `+0.022` 的显著泛化提升。

---

## 方案一：CASMI26 f5 bonds - Version 1（最终银牌方案，Private 0.387 / Public 0.533）

[`CASMI26 f5 bonds - Version 1`](https://www.kaggle.com/code/gloriachen0816/casmi26-f5-bonds?scriptVersionId=382307380) 是一套**多证据分层门控重排流水线**，由 [`finish_rank.py`](src/finish_rank.py) 统一调度。其核心思想是：**先用仪器批校准质量、扩展结构库与实测参考谱把候选池做准、做全，再在严格的多重物理与化学门控下，允许双家族谱图模型与 PhysBreak 键断裂模型共同裁决 Rank-1。**

### 整体流程

```text
十二模型基础排序 + P1 850,819 扩展结构库
  ├──▶ [1] 10 加合物批校准母离子质量软重排 (calibrated_rank.py)
  ├──▶ [2] 扩展库检索一致性复核，若首位无参考谱背书则可提拔 (retrieval_agreement.py)
  ├──▶ [3] P2 实测参考谱一对一峰匹配 + 第二张谱独立互证 (library_vote.py)
  ├──▶ [4] 元素子分子式守恒似然，扣减密集子质量偶然命中 (subformula.py)
  └──▶ [5] 双家族谱图共识 + PhysBreak(SetTransformer+LightGBM) 四重门控裁决首位 (paired_rank.py / bond_rank.py)
```

### 1. 批校准 10 加合物母离子质量约束（`calibrated_rank.py`）

不同仪器或批次往往存在数 ppm 的系统性质量漂移，直接按绝对 0 ppm 过滤容易误杀真值。本模块首先覆盖 10 类常见正/负离子加合物的质量偏移：
`[M+H]+`、`[M-H]-`、`[M+NH4]+`、`[M+Na]+`、`[M+K]+`、`[M+Cl]-`、`[M+CH2O2-H]-`（含 `[M+HCOO]-`）、`[M-H2O+H]+`、`[M-2H2O+H]+`、`[M-H2O-H]-`。

- **整批漂移估计**：对批内所有分子的初始首位候选计算有符号母离子误差（ppm），取满足 $|e| \le 7\text{ ppm}$ 样本的中位数作为整批仪器漂移中心 $\hat{c}$（有效样本数 $< 12$ 时回退至 $1.0\text{ ppm}$）。
- **软惩罚重排（不丢弃候选）**：以校准后残差 $d_i = |e_i - \hat{c}|$ 构造平滑代价函数，对第 2–25 位重排：
  $$\text{cost}(i) = \ln(i + 1) + \min\!\left(2.5,\ \frac{1}{2}\left(\frac{\max(0,\ d_i - 2.0)}{2.5}\right)^2\right)$$
- **极端质量失配首位兜底**：仅当原首位校准残差 $d_0 \ge 7\text{ ppm}$ 且前 5 名中存在 $d_j \le 3\text{ ppm}$ 的高相容候选时，才将该候选前移至首位。

### 2. P1 扩展结构库检索一致性复核（`structure_library.py`、`retrieval_agreement.py`）

先将主候选库与 P2 公开谱库合并至 **850,819** 个结构，按中性质量窗口与谱图/碎片打分生成扩库提案。随后进入一致性复核：
- 若当前首位已获得 P2 实测参考谱直接背书（`supports_first`），则**跳过本步**以保护高置信参考谱命中。
- 否则，扩库第一名提案必须**同时通过全部五项门控**才允许提拔至 Rank-1：
  1. 跨模型强度：`x1_z >= 1.0`、`np4_z >= 1.0` 且 `fragments_z > 0`；
  2. 质量相容：批校准母离子残差 $\le 3\text{ ppm}$；
  3. 提案显著性：相对次优不同结构的混合分数间隔 $\text{gap} \ge 0.5$；
  4. 原谱图模型组均值领先：`advantage > 0`；
  5. 原谱图模型组多数赞成：支持率 `majority >= 0.5`。

### 3. P2 实测参考谱逐峰比对与双谱互证（`library_vote.py`）

针对实测参考谱匹配，重点防止“单一噪点谱偶发高分”导致误换首位：
- **一对一峰匹配**：每张谱图保留 $m/z \in (20,\ \text{precursor}-0.75)$ 的 Top-48 强峰并归一化为概率分布；在容差 $\max(0.005\text{ Da},\ 15\text{ ppm})$ 内强制每个查询峰至多贡献一次，计算平方根余弦相似度与熵相似度的均值 $\text{sim} = \frac{1}{2}(\text{cos} + \text{ent})$（要求匹配峰数 $\ge 5$ 且 $\text{sim} \ge 0.58$）。
- **结构归一与双谱独立互证**：去立体并经 RDKit 互变异构标准化后按 InChIKey 前 14 位聚合，额外寻找**不同扫描编号且不同库谱编号**的第二高相似度 `corroboration`：
  $$\text{rank} = \text{sim}_{\max} + 0.25 \cdot \max(0,\ \text{corroboration} - 0.6)$$
- **分级插入门控**：
  - 满足 $\text{sim} \ge 0.85$ 且命中峰 $\ge 8$ 时插入第 2 位；基础阈值（$\text{sim} \ge 0.75$、命中峰 $\ge 6$、领先差 $\ge 0.04$）时插入第 5 位；
  - 仅当 $\text{sim} \ge 0.89$、命中峰 $\ge 10$、独立双谱互证 `corroboration >= 0.78`、领先差 $\ge 0.10$，且原谱图模型组均值领先并过半数支持时，才允许直接提拔至首位。

### 4. 元素子分子式守恒似然（`subformula.py`）

不同分子式的理论碎片密度差异很大，高杂原子或大分子式容易靠“碎片表更密”偶然撞中观测峰。本模块在 `C/H/N/O/P/S/F/Cl/Br/I` 价态与闭壳离子非负整数不饱和度（DBE）约束下精确枚举全部理论子碎片质量，并将真实观测峰 $p$ 与左右偏移 $\pm 0.021\text{ Da}$ 的背景假峰做对比：
$$\text{quality}(p) = L(p) - 0.5 \cdot \frac{L(p - 0.021) + L(p + 0.021)}{2}, \quad L(x) = \exp\!\left(-\frac{d(x)^2}{2\sigma^2}\right)$$
其中 $\sigma = \max(0.0018\text{ Da},\ 6\text{ ppm})$，按截断后的 $\sqrt{\text{intensity}}$ 加权平均得到分子式守恒似然 `fit`，用于过滤子分子式解释能力明显劣于原首位的挑战者。

### 5. 双家族谱图共识 + PhysBreak 键断裂联合裁决首位（`family_rank.py`、`paired_rank.py`、`bond_rank.py`）

这是 `F5` 在私榜上相比无物理断键版本（`F4`，`0.378`）再净增 **`+0.009`**（至 `0.387`）的关键模块：

- **双家族谱图信号**：将参与投票的谱图模型成员按列做 z-score 标准化后，拆分为两个独立家族（前 8 个全量谱图模型 vs 其余留出骨架模型），分别求家族均值后再标准化，得到二维家族信号 $z \in \mathbb{R}^{N \times 2}$。对每个候选计算相对原首位的增益 $\Delta_j = z_j - z_0$、跨家族最弱支持 $\min(\Delta_j)$ 以及对数名次折减净提升 $\text{lift}_j = \overline{\Delta_j} - \ln(1 + j)$。
- **PhysBreak 双路物理断键集成**：调用公开 [PhysBreak](https://www.kaggle.com/datasets/zjzdgrzh/casmi26-physbreak-isomer-v1) 特征与权重（补齐 `[M-H2O-H]-` 离子偏移），同时运行两类异构模型：
  1. **3 层 4 头 `PhysBreakSetTransformer`**（$d_{\text{model}}=128$，对 25 个候选联合做列表级自注意力交互）；
  2. **`LightGBM` 断键树集成**（基于键断裂与天然产物中性丢失物理特征）。
  两路输出均在当前分子的 25 个候选内部做零均值单位方差标准化，得到 $(a_j, b_j)$。
- **四重联合门控换首位**：按 `lift` 从高到低遍历挑战者，仅当**同时满足以下全部四项条件**时才替换 Rank-1：
  1. **双家族共识通过**：$\min(\Delta_j) \ge 0.5$ 且 $\text{lift}_j > 0$；
  2. **质量误差通过**：批校准母离子残差 $\le 4\text{ ppm}$；
  3. **子分子式守恒通过**：$\text{fit}_{\text{pick}} \ge \text{fit}_0 - 0.1$；
  4. **PhysBreak 双路一致严格胜出**：$a_{\text{pick}} > a_0$ **且** $b_{\text{pick}} > b_0$（神经 SetTransformer 与 GBDT 物理断键模型双双支持挑战者）。

---

## 方案二：CASMI26 spectrum vote - Version 1（账号私榜最高，Private 0.392 / Public 0.529）

[`CASMI26 spectrum vote - Version 1`](https://www.kaggle.com/code/gloriachen0816/casmi26-spectrum-vote?scriptVersionId=381529959) 是一套**极简、低自由度、抗分布偏移的全列表谱图共识方案**，核心逻辑仅由 [`cons_guard.py`](src/cons_guard.py) 与 [`spectral_vote.py`](src/spectral_vote.py) 构成。

### 核心机制

1. **参考谱保护分流（`cons_guard.py`）**
   上游十二模型流程中已由高置信实验参考谱直接锁定的分子被标记为受保护列表，**原封不动保留原排序**；仅对非参考谱直接命中的未知分子（`votes` 集合）执行谱图共识重排。
2. **多模型谱图共识打分（`cons_guard.py`）**
   针对每个未受保护的分子，利用互补的神经谱图-分子指纹预测模型（`Spec2FPNet` 残差 MLP、`DreaMS-NP`、`Spec2FPNetV3` 及留出骨架谱图模型组），对 25 个候选分别打分并在列表内部做 z-score 标准化，聚合为单一零均值、单位尺度的谱图共识信号 $s_i$。
3. **全列表（Rank 1–25）统一投票排序（`spectral_vote.py`）**
   对全部 25 个候选（**不锁死 Rank-1**）统一计算：
   $$\text{score}(i) = \frac{1}{4 + i} + 0.05 \cdot s_i, \quad i \in \{0, 1, \dots, 24\}$$
   直接按 $\text{score}(i)$ 稳定降序重排整个候选列表。

### 为什么极简公式反而在私榜拿到全账号最高分（0.392）？

1. **先验衰减斜率与 MRR 指标天然契合**
   - 在头部位置（$i=0 \to 0.250$，$i=1 \to 0.200$），名次先验差值为 $0.050$，恰好等价于要求 Rank-2 挑战者在标准化谱图共识上至少领先原首位 **$+1.0\sigma$** 才能翻盘 Rank-1；对于 Rank-3（$i=2 \to 0.167$），则需领先 **$+1.67\sigma$**。这种平滑非线性门槛既避免了轻易破坏原本正确的首位，又果断纠正了上游排序明显错误的样本。
   - 在中后段位置（如 $i=5 \to 0.111$ 与 $i=6 \to 0.100$，差值仅 $0.011$），仅需 $+0.22\sigma$ 的谱图优势即可前移，高效提升了 Rank 2–25 的倒数排名收益。
2. **极低方差，几乎不存在公榜过拟合自由度**
   全流程只有两个平滑超参数（位置偏移 `4.0` 与信号系数 `0.05`），没有任何针对公榜特定化学分布精调的硬门槛或规则分支。当私榜出现显著化学骨架与采集条件漂移时，这种高偏置、低方差的统一投票反而展现出最强的跨分布稳健性，私榜拿到 **0.392**（高于 `F5` 的 `0.387` `+0.005`，高于锁死 Rank-1 基线 `0.370` **`+0.022`**）。

---

## 两份方案对比与复盘启示

| 维度 | `CASMI26 f5 bonds - Version 1`（银牌计分） | `CASMI26 spectrum vote - Version 1`（私榜最高） |
|---|---|---|
| **公榜 / 私榜 MRR@25** | **0.533** / **0.387**（#231 / 7,425，↑431） | 0.529 / **0.392** |
| **设计哲学** | 多源物理化学证据 + 严格分层门控 | 单一标准化谱图共识 + 平滑位置先验 |
| **Rank-1 策略** | 双家族谱图 + 质量 + 子分子式 + PhysBreak 双路一致时才换首位 | 全列表统一按 $\frac{1}{4+i} + 0.05 s_i$ 竞争，隐式要求头部 $\ge +1.0\sigma$ 翻盘 |
| **核心增益来源** | P1 850k 扩库召回 + 批校准质量 + P2 双谱互证 + PhysBreak 键断裂 | 零硬阈值、低方差全列表重排，对私榜分布偏移极度稳健 |
| **公私榜权衡** | 公榜（0.533）与私榜（0.387）双稳，最容易被选为最终提交 | 公榜略低（0.529）容易在选型时被低估，但私榜泛化上限最高（0.392） |

**核心经验**：
- 在 CASMI 2026 这类存在剧烈公私榜分布偏移的质谱分子鉴定竞赛中，**是否允许强谱图共识与物理断键证据修正 Rank-1** 是决定私榜名次的分水岭。
- 如果重来一次最终双提交选型，最理想的组合恰恰是这两份方案各占一席：**一份 `F5`（高精物理门控 + 扩库召回）稳守公私榜均衡，一份 `spectrum-vote`（极简低方差全列表共识）对冲私榜分布漂移**。

---

## 核心代码对应关系

| 文件 | 所属方案 | 核心职责 |
|---|---|---|
| [finish_rank.py](src/finish_rank.py) | `f5-bonds` | 串联 `f5-bonds` 完整五阶段流水线与输出 |
| [calibrated_rank.py](src/calibrated_rank.py) | `f5-bonds` | 10 加合物批漂移估计与软惩罚质量重排 |
| [structure_library.py](src/structure_library.py)、[catalogue_rank.py](src/catalogue_rank.py) | `f5-bonds` | 合并主库与 P2 扩至 850,819 结构并检索提案 |
| [retrieval_agreement.py](src/retrieval_agreement.py) | `f5-bonds` | 扩库提案与原始谱图模型组的一致性五重门控复核 |
| [library_vote.py](src/library_vote.py) | `f5-bonds` | P2 实测参考谱一对一峰匹配（余弦+熵）与双谱独立互证 |
| [subformula.py](src/subformula.py) | `f5-bonds` | 价态/DBE 约束子分子式枚举与偏移峰背景扣减似然 |
| [family_rank.py](src/family_rank.py)、[paired_rank.py](src/paired_rank.py) | `f5-bonds` | 双家族谱图模型标准化对比与首位四重门控裁决 |
| [bond_rank.py](src/bond_rank.py) | `f5-bonds` | PhysBreak（SetTransformer + LightGBM）物理断键双路打分 |
| [cons_guard.py](src/cons_guard.py) | 共同组件 | Spec2FPNet / DreaMS-NP / Spec2FPNetV3 推理与参考谱保护 |
| [spectral_vote.py](src/spectral_vote.py) | `spectrum-vote` | 全列表 $\frac{1}{4+i} + 0.05 s_i$ 统一投票重排 |

## 运行环境和致谢资料

[依赖清单](requirements.txt) 用于 Python 推理环境，结构标准化与评分使用 RDKit 2026.03.3，模型权重与公开谱库在超算和 Kaggle 环境中单独加载。

- 公开基线参考：[Mizero Lucky Gall 的六模型版本](https://www.kaggle.com/code/mizeroluckygall/casmi26-six-model-fusion-neural-rank-1-swap) 与 [十二模型版本](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion)
- 交叉验证与训练划分：[jnliang 的训练代码与划分](https://www.kaggle.com/datasets/jnliang/casmi26-scorers-training-code)
- 物理断键与公开谱库：[PhysBreak](https://www.kaggle.com/datasets/zjzdgrzh/casmi26-physbreak-isomer-v1)、[P2 公开谱库](https://www.kaggle.com/datasets/oxfffs/casmi26-p2-clean-speclib)、[NP4](https://www.kaggle.com/datasets/c0nn1e/casmi26-spectrum-scorer-np4ens)
