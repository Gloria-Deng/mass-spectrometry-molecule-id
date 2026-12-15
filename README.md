# CASMI 2026 串联质谱分子鉴定

输入是同一未知分子在不同条件下测得的一组串联质谱（MS/MS），程序为每个分子输出至多 25 个按置信度排序的 2D 化学结构（SMILES）。[Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) 使用 [MRR@25](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank) 评分：正确结构出现在第 $r$ 位时得 $1/r$ 分，前 25 位均未命中得 0 分。

## 最终成绩与排名

- **私榜排名**：**第 231 / 7,425 名**（**Top 3.1%，银牌**，较公榜上升 **+431 位**）
- **官方私榜得分**：**0.387**（[`casmi26-f5-bonds` v1](https://www.kaggle.com/code/gloriachen0816/casmi26-f5-bonds)，提交编号 `59844288`，公榜 `0.533`）
- **公榜最高分 / 排名**：**0.533**（第 662 / 7,425 名，Top 8.9%）
- **账号未入选最高私榜参考**：**0.392**（`spectrum-vote`，提交编号 `59730006`，公榜 `0.529`）；**0.388**（[`casmi26-p5-fusion` v2](https://www.kaggle.com/code/gloriachen0816/casmi26-p5-fusion)，提交编号 `59784598`，公榜 `0.530`）
- **总提交次数**：76 次（私榜基于约 69% 测试数据计算，最终名次以 Kaggle 官方复核为准）

## 核心方案

最终银牌提交 `F5 (casmi26-f5-bonds)` 采用**多模型谱图共识 + 扩展结构库检索 + 批校准母离子质量约束 + 物理断键证据裁决**的多阶段重排流水线，在不依赖过拟合公榜阈值的前提下提升跨骨架泛化能力：

1. **十二模型基础融合与参考谱保护（`cons_guard.py`）**
   在十二模型（Rank 2–25 融合）候选排序基础上，结合 Spec2FPNet、DreaMS-NP 与 Spec2FPNetV3 的预测分数，对高置信度实测参考谱的首选匹配提供保护。
2. **P1 扩展结构库检索（`structure_library.py`、`catalogue_rank.py`）**
   合并主结构库与 P2 公开谱库，将检索范围扩展至 **850,819** 个候选结构，按中性质量窗口检索并结合谱图模型与碎片匹配补充原始候选池中遗漏的分子。
3. **10 加合物批校准母离子质量约束（`calibrated_rank.py`、`mass_feasibility_cli.py`）**
   覆盖 10 种常见正离子加合物的质量偏移，基于整批未知谱图的质量残差中位数估计仪器系统漂移并校准，再比较候选结构的精确质量相容性。
4. **检索一致性与 P2 实验参考谱复核（`retrieval_agreement.py`、`library_vote.py`）**
   将扩展库检索结果与原始候选池的谱图得分做交叉一致性复核，同时在 P2 实测参考谱库中进行逐峰相似度比对，引入第二高匹配谱的支持度抑制单谱偶发误报。
5. **元素子分子式似然与区分性碎片（`subformula.py`、`diagnostic_peaks.py`）**
   按元素组成与价态约束枚举碎片子分子式，用偏移峰估算偶然命中背景率；对环状诊断碎片加权，并降低多个同分异构体都能解释的共有峰权重。
6. **双家族谱图共识 + PhysBreak 键断裂首位裁决（`paired_rank.py`、`bond_rank.py`、`finish_rank.py`）**
   针对同分异构体与高不确定性样本，不再机械锁死原始 Rank-1，而是允许双家族谱图模型（8 个全量谱图模型 + 4 个留出骨架模型）与 [PhysBreak](https://www.kaggle.com/datasets/zjzdgrzh/casmi26-physbreak-isomer-v1) 键断裂及天然产物中性丢失物理证据联合裁决首位。

## 提交对照与私榜泛化复盘

下表汇总收官阶段主要提交的公榜与私榜 MRR@25（所有分数均来自 Kaggle 官方评测）：

| 提交编号 | 版本名称 | 核心策略 | 公榜 MRR@25 | 私榜 MRR@25 | 说明 |
|---|---|---|---:|---:|---|
| `59844288` | **F5 (`casmi26-f5-bonds` v1)** | 10 加合物批校准 + P1 扩库 + 检索一致性 + P2 参考谱 + 双家族共识 + PhysBreak 断键裁决 | **0.533** | **0.387** | **最终银牌计分（#231 / 7,425，↑431）** |
| `59871496` | **F4 (`casmi26-f4-paired` v1)** | 批校准质量 + P1 扩库 + 子分子式似然 + 双家族首位裁决 | 0.533 | 0.378 | **最终入选备选提交**（无 PhysBreak 断键项） |
| `59871500` | F2 (`casmi26-f2-concord` v1) | 批校准质量 + P1 扩库 + 检索一致性复核 | 0.533 | 0.372 | 保守首位策略 |
| `59871503` | F3 (`casmi26-f3-reserve` v1) | 锁定 P1 首位 + 被挤出候选保留池 + P2 参考谱 | 0.533 | 0.370 | 锁死 Rank-1 |
| `59871507` | F1 (`casmi26-f1-precision` v1) | 10 加合物批校准质量 + P1 扩库 | 0.533 | 0.370 | 锁死 Rank-1 |
| `59784598` | P5 (`casmi26-p5-fusion` v2) | 多模型谱图融合 + 碎片与扩库重排 | 0.530 | 0.388 | 未入选，私榜高于 F5 (+0.001) |
| `59784614` | P3 (`casmi26-p3-agreement` v1) | 扩库检索一致性 + 谱图模型重排 | 0.530 | 0.379 | — |
| `59784620` | P2 (`casmi26-p2-isomers` v1) | 同分异构体区分性碎片与子分子式重排 | 0.528 | 0.375 | — |
| `59784608` | P1 (`casmi26-p1-library` v1) | 保留十二模型前五 + 扩库至 850,819 结构 | 0.533 | 0.370 | 锁死 Rank-1 |
| `59784629` | P4 (`casmi26-p4-references` v2) | 实测参考谱匹配增强 | 0.532 | 0.370 | — |
| `59730006` | `spectrum-vote` v1 | 全列表谱图共识 + 高置信参考谱保护 | 0.529 | **0.392** | 账号历史最高私榜（未入选） |
| `59733910` | `ring-consensus` v1 | 环状诊断碎片 + 扩库谱图共识 | 0.531 | 0.376 | — |
| `59726153` | 十二模型 R2–25 基准 | 公开十二模型基线复现 | 0.532 | 0.370 | 基准参照 |

**核心泛化发现**：
- 最终提交的五个版本（`F1–F5`）在公榜上全部同为 **0.533**，但在私榜上清晰拉开了 **+0.017 MRR** 的差距（`F1/F3 0.370` < `F2 0.372` < `F4 0.378` < `F5 0.387`），与本地骨架留出交叉验证的排序完全一致。
- 锁死公开十二模型 Rank-1 的策略（`P1`、`F1`、`F3`）在私榜上停留在 `0.370`；而允许跨家族谱图模型共识与物理断键证据重新裁决首位的方案（`F5 0.387`、`P5 0.388`、`spectrum-vote 0.392`）在私榜上获得了 `+0.017` 至 `+0.022` 的显著泛化收益，成为私榜逆袭 **+431 名**的核心原因。

## 本地独立验证与超算四家族探索

### 1. 独立验证组（已用于提交选型）

| 独立验证组 | 原排序 | 三模型逆向预测 | 允许谱图模型调整首位 |
|---|---:|---:|---:|
| 训练集以外的 77 个结构 | 0.39459 | 0.44141 | 0.50984 |
| 公开谱库中另 529 个库内结构 | 0.48333 | 0.53176 | 0.57908 |

- 公开验证资料的 492 条记录对应 416 个不同结构，按原始与标准化 InChIKey 前 14 位（RDKit 2026.03.3 去立体与互变异构统一）排除训练集重叠后余 77 个结构。
- 同仪器的 205 个天然产物用于验证四个留出对应骨架的模型：原排序 `0.82785`，加入模型分数后升至 `0.86210`，首位命中由 150 个升至 161 个。
- 公开谱库的 529 个结构要求已存在于检索库，仅用于衡量库内重排质量，不用于估计库外命中率。

### 2. 收官日超算四家族融合探索（仅本地超算验证，未提交）

在截止前我们在超算节点上进一步完成了面向 6 个验证面板（共 2,056 个分子）的 Murcko 骨架留出交叉验证，探索将四类异构信号统一融合：
- **正向/逆向神经质谱模型**：`TimsNP-EdgeAttnDAG-V14` + `GenFwdDAG-V12` / `NeuralRRKM`（`forward_dag_rank.py`）
- **谱图指纹相似度**：`DreaMSFP-D3` Morgan 指纹打分（`dreams_rank.py`）
- **物理键断裂与同分子式间隔**：`PhysBreak v3` 与同分子式候选边际校正（`grand_fusion.py`）

该四家族融合在 6 面板本地骨架留出评估中将 Macro-6 MRR 从 `0.5822` 提升至 `0.6042`。由于截止当日 Kaggle T4 批处理队列排队超时，该扩展分支未能在关榜前完成提交；相关推理模块一并保留在 `src/` 目录中供研究复现。

## 代码结构

| 文件 | 用途 |
|---|---|
| [cons_guard.py](src/cons_guard.py) | 组合 Spec2FPNet、DreaMS-NP 与 Spec2FPNetV3 的预测，保留高相似参考谱的首选 |
| [spectral_vote.py](src/spectral_vote.py) | 按原名次和标准化谱图分数重新排列候选（`spectrum-vote` 核心） |
| [fragment_rank.py](src/fragment_rank.py) | 估计单次断键后的碎片质量并与观测峰比较 |
| [consensus_order.py](src/consensus_order.py) | 把模型得分对齐到较早的候选顺序，仅在多模型同时支持时用碎片匹配加权 |
| [np4_rank.py](src/np4_rank.py) | 对候选计算 NP4 组合模型的逐谱分数 |
| [generative_score.py](src/generative_score.py) | 调用 GenFwdDAG 与 NeuralRRKM 预测谱图，比较预测峰和实测峰 |
| [structure_library.py](src/structure_library.py) | 合并主库与 P2 的结构（850,819 结构），按中性质量、谱图模型和碎片匹配检索 |
| [catalogue_rank.py](src/catalogue_rank.py) | 保留已有前五名，在其后按独立检索结果加入新结构 |
| [calibrated_rank.py](src/calibrated_rank.py) | 分别扣除 10 种离子加合物对应的质量偏移，估计整批仪器漂移后比较候选 |
| [retrieval_agreement.py](src/retrieval_agreement.py) | 将检索结果与原候选中的谱图分数比较，复核明显领先的检索结果 |
| [reserve_rank.py](src/reserve_rank.py) | 在取前 25 名之前，重新考虑质量相符的被挤出候选并用实测谱复核 |
| [subformula.py](src/subformula.py) | 按元素数和价态约束枚举可能的碎片质量，用偏移峰估算偶然匹配率 |
| [family_rank.py](src/family_rank.py)、[paired_rank.py](src/paired_rank.py) | 比较双家族谱图模型对首位的判断，兼顾原有名次和碎片解释能力 |
| [bond_rank.py](src/bond_rank.py) | 使用 [PhysBreak](https://www.kaggle.com/datasets/zjzdgrzh/casmi26-physbreak-isomer-v1) 比较键断裂与天然产物常见的中性丢失（`F5` 核心） |
| [finish_rank.py](src/finish_rank.py) | 在已有参考谱保护条件下应用各提交版本的最终排序 |
| [diagnostic_peaks.py](src/diagnostic_peaks.py) | 评估环状诊断碎片，并降低多个候选都能解释的共有峰权重 |
| [order_candidates.py](src/order_candidates.py) | 比较同分子式结构，按两组模型支持度、质量误差和特征碎片选择首位 |
| [library_vote.py](src/library_vote.py) | 在实测参考谱中逐峰匹配，比较谱图相似度与第二张谱的支持程度 |
| [mass_feasibility_cli.py](src/mass_feasibility_cli.py) | 独立计算母离子质量误差与加合物相容性 |
| [dreams_rank.py](src/dreams_rank.py)、[forward_dag_rank.py](src/forward_dag_rank.py)、[grand_fusion.py](src/grand_fusion.py) | 超算验证的四家族扩展推理模块（DreaMSFP-D3、GenFwdDAG-V12/RRKM 与 6 面板融合） |
| [train_ranker.py](src/train_ranker.py)、[fuse_rankers.py](src/fuse_rankers.py) | 训练和组合早期的 GBDT 排序器（LambdaRank / YetiRank） |

## 运行环境和致谢资料

[依赖清单](requirements.txt) 用于 Python 推理环境，结构标准化与评分使用 RDKit 2026.03.3，模型权重和公开谱库在超算与 Kaggle 环境中单独加载。

- 公开基线参考：[Mizero Lucky Gall 的六模型版本](https://www.kaggle.com/code/mizeroluckygall/casmi26-six-model-fusion-neural-rank-1-swap) 与 [十二模型版本](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion)
- 交叉验证与训练划分：[jnliang 的训练代码与划分](https://www.kaggle.com/datasets/jnliang/casmi26-scorers-training-code)
- 验证与谱库资料：[eval492](https://www.kaggle.com/datasets/bnleft/casmi26-v12-eval492-bundle)、[P2 公开谱库](https://www.kaggle.com/datasets/oxfffs/casmi26-p2-clean-speclib)
- 可选扩展模型：[PhysBreak](https://www.kaggle.com/datasets/zjzdgrzh/casmi26-physbreak-isomer-v1)、[NP4](https://www.kaggle.com/datasets/c0nn1e/casmi26-spectrum-scorer-np4ens)、[GenFwdDAG 与 NeuralRRKM](https://www.kaggle.com/datasets/raykkretzschmar/casmi26-gen-v12-rrkm)
