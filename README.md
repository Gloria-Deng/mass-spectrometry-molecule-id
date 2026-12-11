# 串联质谱分子结构鉴定与化学可行性重排序（CASMI 2026）

**Kaggle Enveda CASMI26 Molecule Identification from Mass Spectra** 独立工程解决方案。面对未知分子结构的串联质谱（MS/MS）高通量检索任务，结合前体-加合物物理可行性过滤、多损失梯度提升列表排序器以及多神经逆向模型一致性门控重排，以 **MRR@25** 为核心评测指标持续刷新成绩。

---

## 核心实验与榜单成绩（持续刷新）

| 实验 / 榜单阶段 | 验证指标（MRR@25） | 说明 |
|---|---|---|
| **最新公开榜成绩（2026-12-09，Sub `59621010`）** | **0.531** | 六模型融合重锁最佳配置（`0.509` → `0.521` → `0.523` → **`0.531`**） |
| **三神经逆向模型位置先验门控面板测试** | **0.7132 → 0.7165**（`w=1.0`, `lock_k=1`） | 492 分子内部面板稳定提升 `+0.0033` 且锁定第 1 名零回撤风险 |
| **MassSpecGym 离线纯质量可行性重排** | **0.7433 → 0.8192（+0.0759）** | 零泄漏前体质量、RDB 不饱和度与中性丢失物理约束重排 |

---

## 原创技术方案

1. **三模型神经逆向预测一致性重排与保护门控（`src/cons_guard.py`）**：
   - 设计结合 `Spec2FPNet`、`DreaMS-NP` 与 `Spec2FPNetV3` 指纹反演得分的位置先验混入策略（\(\text{score}_j = \frac{1}{3+j+1} + 0.05 w \cdot \text{clip}(z_j, \pm 2.5)\)），配备首位锁定（`lock_k=1`）与非法重金属元素过滤 / 加合物别名归一化，兼顾中段排序抬升与 Rank-1 安全保护。
2. **零参数物理质量与加合物可行性重排序（`src/mass_feasibility_numpy.py`、`src/mass_feasibility_cli.py`、`src/compare_mass_calibration.py`）**：
   - 基于单同位素质量精密度（ppm）与电离加合物质量守恒约束过滤不合法分子候选，并校准跨谱库一致性分数（`src/consensus.py`、`src/compare_agreement.py`）。
3. **多损失列表式排序器与类内 Z-Score 融合（`src/train_ranker.py`、`src/fuse_rankers.py`）**：
   - 对接 LightGBM LambdaRank 与 CatBoost YetiRank / QuerySoftMax，每张谱图候选内部独立均值-方差标准化后集成并做分组统计校验（`src/adapt_bench_lean_1205.py`）。

---

## 仓库结构

```text
mass-spectrometry-molecule-id/
├── src/
│   ├── cons_guard.py                      # 三神经模型共识保护门控与残差指纹 MLP 推理器
│   ├── mass_feasibility_numpy.py / _cli.py# 零参数物理质量与加合物可行性重排引擎
│   ├── consensus.py / compare_*.py        # 互变异构体去重与多模型一致性校验工具
│   ├── train_ranker.py / fuse_rankers.py  # LambdaRank/YetiRank 训练与列表 Z-Score 融合
│   ├── adapt_bench_lean_1205.py / score_bench_1205.py / strat_bench_1205.py
│   └── audit_coverage.py                  # InChIKey-14 分子骨架覆盖审计
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt
python src/train_ranker.py
python src/fuse_rankers.py
python src/mass_feasibility_cli.py --data data --root work --out outputs
```
