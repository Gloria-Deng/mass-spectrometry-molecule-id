# 串联质谱分子结构鉴定与化学可行性重排序（CASMI 2026）

**Kaggle Enveda CASMI26 Molecule Identification from Mass Spectra** 独立工程解决方案。面对未知分子式/结构的高分辨二级串联质谱（MS/MS）检索排序任务，以 **MRR@25（前 25 位倒数平均排名）** 为优化目标，结合电离加合物物理质量可行性约束与多样化列表排序学习框架提升候选检索精度。

---

## 核心实验与榜单成绩

| 评测维度 | 验证指标（MRR@25） | 核心说明 |
|---|---|---|
| **公开榜（Public LB）** | **0.509** | 结合结构特征排序模型与化学质量/加合物约束重打分 |
| **MassSpecGym 离线重排序增益** | **0.7433 → 0.8192（+0.0759）** | 纯 NumPy 质量-加合物可行性重排（零泄漏同位素/中性丢失物理校验） |

---

## 原创技术设计

1. **零参数物理质量与加合物可行性重排序（`src/mass_feasibility_numpy.py`、`src/mass_feasibility_cli.py`）**：
   - 依据前体精确质荷比（Precursor m/z）、仪器质量精度（ppm 容差）以及常见电离加合物模式（`[M+H]+`, `[M+Na]+`, `[M-H]-` 等）精确校验候选分子式的同位素单同位素质量一致性和氢不饱和度（RDB/DBE）边界；
   - 对违反物理质量定律或价态规则的候选分子施加硬/软惩罚，实现无需重训检索模型即可稳定抬升排序。
2. **多损失列表式排序模型集群（`src/train_ranker.py`）**：
   - 在严格防泄漏的 5 折交叉验证框架下对比 **LightGBM LambdaRank（NDCG 优化）**、加深正则化分支与 **CatBoost QuerySoftMax / YetiRank**；
   - 报告配对折叠均差及 t 检验显著性，精准筛选与基线形成互补的多样化排序头。
3. **候选列表内 Z-Score 归一化融合（`src/fuse_rankers.py`）**：
   - 先在每张谱图各自的候选分子列表内部完成均值-方差标准化，消除不同分子谱图得分尺度漂移，再网格搜索最优多损失加权权重。
4. **质谱开源库覆盖率与分子骨架重叠审计（`src/audit_coverage.py`）**：
   - 基于 14 位 InChIKey 与标准 SMILES 快速审计测试谱图分子骨架分布特征，防止评测偏差。

---

## 仓库结构

```text
mass-spectrometry-molecule-id/
├── src/
│   ├── mass_feasibility_numpy.py  # 轻量 NumPy 前体质量/加合物物理可行性重排内核
│   ├── mass_feasibility_cli.py    # 大规模候选谱图并行质量可行性重排工具
│   ├── train_ranker.py            # 5 折 LambdaRank / YetiRank / QuerySoftMax 排序器训练
│   ├── fuse_rankers.py            # 列表内 Z-Score 对齐与最优权重集成工具
│   └── audit_coverage.py          # 分子骨架（InChIKey-14）重叠覆盖率审计脚本
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 训练列表式排序器并评估 5 折 MRR 增益
python src/train_ranker.py

# 2. 对多损失排序模型进行列表内标准化融合
python src/fuse_rankers.py

# 3. 执行前体质量与加合物物理可行性重排
python src/mass_feasibility_cli.py --data data --root work --out outputs
```
