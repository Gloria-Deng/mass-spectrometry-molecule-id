# CASMI 2026 — Molecule Identification From Mass Spectra

Given a set of tandem mass spectra (MS/MS) acquired under different experimental conditions for an unknown small molecule, the task is to predict up to 25 ranked 2D chemical structures (SMILES) ordered by confidence. The [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) competition evaluates predictions using [MRR@25](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank): if the ground-truth structure appears at rank $r \in \{1, \dots, 25\}$, the score is $1/r$; otherwise, the score is $0$.

## Final Standing & Highlighted Solutions

This repository focuses on the two most representative solutions from our 76 submissions: our **final Silver-Medal selected submission** and our **highest-scoring Private Leaderboard submission**:

| Role | Solution (Kaggle Notebook) | Submission ID | Public MRR@25 | Private MRR@25 | Outcome |
|---|---|---|---:|---:|---|
| **Best Final Submission (Silver Medal)** | [**CASMI26 f5 bonds - Version 1**](https://www.kaggle.com/code/gloriachen0816/casmi26-f5-bonds?scriptVersionId=382307380) | `59844288` | **0.533** | **0.387** | **Rank #226 / 7,275 (Top 3.1%, Silver Medal, +436 shakeup)** |
| **Best Private Score (Unselected)** | [**CASMI26 spectrum vote - Version 1**](https://www.kaggle.com/code/gloriachen0816/casmi26-spectrum-vote?scriptVersionId=381529959) | `59730006` | 0.529 | **0.392** | Highest Private LB score across all 76 submissions |

> Note: Finalized Kaggle Private Leaderboard standing (evaluated on ~69% of the test data, awarded December 15, 2026). Both solutions break away from the conservative "lock Rank-1 from the public 12-model baseline" strategy (which scored `0.370` on the Private LB), achieving **+0.017** to **+0.022** Private LB gains through **multi-gate physicochemical adjudication** and **low-variance full-list spectral voting**, respectively.

![Kaggle Silver Medal Certificate](assets/kaggle_silver_medal_certificate.jpg)

---

## Solution 1: CASMI26 f5 bonds - Version 1 (Silver Medal, Private 0.387 / Public 0.533)

[`CASMI26 f5 bonds - Version 1`](https://www.kaggle.com/code/gloriachen0816/casmi26-f5-bonds?scriptVersionId=382307380) is a **multi-evidence, hierarchically gated reranking pipeline** orchestrated by [`finish_rank.py`](src/finish_rank.py). The core design principle is to first improve candidate recall and mass/spectral precision using batch-calibrated precursor masses, an expanded structure catalogue, and experimental spectral libraries, and then allow dual-family spectral consensus and PhysBreak bond-cleavage models to jointly adjudicate Rank-1 under strict physicochemical gates.

### Pipeline Overview

```text
12-Model Base Ranking + P1 Expanded Structure Catalogue (850,819 structures)
  ├──▶ [1] Batch-Calibrated 10-Adduct Precursor Mass Soft Reranking (calibrated_rank.py)
  ├──▶ [2] Expanded Catalogue Retrieval Concordance Check (retrieval_agreement.py)
  ├──▶ [3] P2 Experimental Reference Spectral Matching + Second-Spectrum Corroboration (library_vote.py)
  ├──▶ [4] Elemental Subformula Conservation Likelihood with Shifted-Peak Null Discounting (subformula.py)
  └──▶ [5] Dual-Family Spectral Consensus + PhysBreak (SetTransformer + LightGBM) 4-Gate Rank-1 Adjudication (paired_rank.py / bond_rank.py)
```

### 1. Batch-Calibrated 10-Adduct Precursor Mass Feasibility (`calibrated_rank.py`)

Different instruments and acquisition batches often exhibit systematic mass calibration offsets of several ppm, so hard filtering around 0 ppm risks dropping true candidates. We model 10 common positive/negative ion adducts (`[M+H]+`, `[M-H]-`, `[M+NH4]+`, `[M+Na]+`, `[M+K]+`, `[M+Cl]-`, `[M+CH2O2-H]-` including `[M+HCOO]-`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`):

- **Batch Drift Estimation**: Signed precursor mass residuals (in ppm) are computed for the initial Rank-1 candidates across the batch. The median of residuals satisfying $\lvert e \rvert \le 7\text{ ppm}$ is taken as the batch calibration center $\hat{c}$ (falling back to $1.0\text{ ppm}$ if fewer than 12 valid residuals exist).
- **Soft Penalty Reranking (No Candidate Dropping)**: Ranks 2–25 are reordered using the calibrated residual $d_i = \lvert e_i - \hat{c} \rvert$ via a smooth bounded cost:

$$
\text{cost}(i) = \ln(i + 1) + \min\left(2.5,\ \frac{1}{2}\left(\frac{\max(0,\ d_i - 2.0)}{2.5}\right)^2\right)
$$

- **Extreme Leader Mismatch Fallback**: Only when the initial Rank-1 candidate has $d_0 \ge 7\text{ ppm}$ and a top-5 candidate satisfies $d_j \le 3\text{ ppm}$ is that top-5 candidate promoted to Rank-1.

### 2. Expanded Catalogue Retrieval Concordance (`structure_library.py`, `retrieval_agreement.py`)

The main candidate pool and the P2 public spectral library are merged into **850,819** unique structures, from which neutral-mass-window retrieval proposals are generated using spectral and fragment scorers.

- If the current Rank-1 candidate already has direct experimental reference backing (`supports_first`), this step is **skipped** to protect high-confidence library matches.
- Otherwise, the top retrieval proposal is promoted to Rank-1 only if it passes **all five gates simultaneously**:
  1. **Cross-scorer strength**: `x1_z >= 1.0`, `np4_z >= 1.0`, and `fragments_z > 0`;
  2. **Mass feasibility**: Calibrated precursor residual $\le 3\text{ ppm}$;
  3. **Proposal margin**: Hybrid score gap over the next distinct structure $\text{gap} \ge 0.5$;
  4. **Mean spectral advantage**: Positive mean score advantage over the current Rank-1 across the original spectral model ensemble;
  5. **Ensemble majority**: At least $50\%$ of individual spectral models prefer the proposal over the current Rank-1.

### 3. P2 Experimental Reference Matching & Dual-Spectrum Corroboration (`library_vote.py`)

To prevent spurious single-spectrum noise matches from hijacking Rank-1:

- **One-to-One Peak Matching**: Each spectrum retains its top 48 peaks in $m/z \in (20,\ \text{precursor} - 0.75)$, normalized to a probability distribution. Within tolerance $\max(0.005\text{ Da},\ 15\text{ ppm})$, each query peak is matched at most once to compute the average of square-root cosine similarity and spectral entropy similarity, $\text{sim} = \frac{1}{2}(\text{cos} + \text{ent})$ (requiring $\ge 5$ matched peaks and $\text{sim} \ge 0.58$).
- **Structure Canonicalization & Independent Corroboration**: Candidates are aggregated by the first 14 characters of their stereo-stripped, RDKit tautomer-canonicalized InChIKey. For each structure, we find a second matching score `corroboration` from a **different query scan and a different library spectrum index**:

$$
\text{rank} = \text{sim}_{\max} + 0.25 \cdot \max(0,\ \text{corroboration} - 0.6)
$$

- **Tiered Insertion & Promotion**:
  - Inserts at rank 2 when $\text{sim} \ge 0.85$ and matched peaks $\ge 8$ (or rank 5 at $\text{sim} \ge 0.75$, peaks $\ge 6$, $\text{gap} \ge 0.04$);
  - Promotes to Rank-1 only when $\text{sim} \ge 0.89$, matched peaks $\ge 10$, `corroboration >= 0.78`, $\text{gap} \ge 0.10$, and the original spectral model ensemble shows both positive mean advantage and $\ge 50\%$ member agreement.

### 4. Elemental Subformula Conservation Likelihood (`subformula.py`)

Molecular formulas with more heteroatoms or larger sizes produce denser theoretical fragment grids, inflating random peak coincidences. Under valence and closed-shell non-negative integer double-bond-equivalent (DBE) constraints across `C/H/N/O/P/S/F/Cl/Br/I`, we enumerate all valid subformula masses and compare true peaks $p$ against $\pm 0.021\text{ Da}$ shifted null peaks:

$$
\text{quality}(p) = L(p) - 0.5 \cdot \frac{L(p - 0.021) + L(p + 0.021)}{2}, \quad L(x) = \exp\left(-\frac{d(x)^2}{2\sigma^2}\right)
$$

where $\sigma = \max(0.0018\text{ Da},\ 6\text{ ppm})$. Averaging $\text{quality}(p)$ weighted by clipped $\sqrt{\text{intensity}}$ yields `fit`, which filters out challengers whose subformula explanation is significantly worse than the current Rank-1.

### 5. Dual-Family Spectral Consensus + PhysBreak Bond-Cleavage Adjudication (`family_rank.py`, `paired_rank.py`, `bond_rank.py`)

This final stage accounts for the **+0.009** Private LB jump from `F4` (`0.378`, without PhysBreak) to `F5` (`0.387`):

- **Dual-Family Spectral Signal**: Individual spectral model scores are z-scored per molecule and partitioned into two families (the 8 full-data spectral models vs. the held-out-scaffold spectral models), averaged per family, and re-standardized into $z \in \mathbb{R}^{N \times 2}$. For candidate $j$, we compute $\Delta_j = z_j - z_0$, worst-family margin $\min(\Delta_j)$, and rank-discounted lift $\text{lift}_j = \overline{\Delta_j} - \ln(1 + j)$.
- **PhysBreak Dual-Branch Cleavage Ensemble**: Using [PhysBreak](https://www.kaggle.com/datasets/zjzdgrzh/casmi26-physbreak-isomer-v1) bond-cleavage and natural-product neutral-loss features (extended with the `[M-H2O-H]-` adduct shift), we run two heterogeneous architectures:
  1. A 3-layer, 4-head **`PhysBreakSetTransformer`** ($d_{\text{model}} = 128$) performing listwise self-attention over all 25 candidates;
  2. A **`LightGBM`** bond-cleavage tree ensemble.
  Both outputs are zero-mean, unit-variance standardized within each molecule's 25 candidates to produce $(a_j, b_j)$.
- **Four-Gate Rank-1 Replacement**: Iterating challengers in descending order of `lift`, Rank-1 is replaced only if **all four conditions hold**:
  1. **Dual-family consensus**: $\min(\Delta_j) \ge 0.5$ and $\text{lift}_j > 0$;
  2. **Mass feasibility**: Calibrated precursor residual $\le 4\text{ ppm}$;
  3. **Subformula conservation**: $\text{fit}_{\text{pick}} \ge \text{fit}_0 - 0.1$;
  4. **Strict dual-branch PhysBreak agreement**: $a_{\text{pick}} > a_0$ **and** $b_{\text{pick}} > b_0$ (both the SetTransformer and LightGBM cleavage models strictly prefer the challenger).

---

## Solution 2: CASMI26 spectrum vote - Version 1 (Best Private Score, Private 0.392 / Public 0.529)

[`CASMI26 spectrum vote - Version 1`](https://www.kaggle.com/code/gloriachen0816/casmi26-spectrum-vote?scriptVersionId=381529959) is a **minimalist, low-variance, distribution-shift-resilient full-list consensus scheme** implemented in [`cons_guard.py`](src/cons_guard.py) and [`spectral_vote.py`](src/spectral_vote.py).

### Mechanism

1. **Protected Reference Routing (`cons_guard.py`)**: Molecules already locked by high-confidence experimental reference matches in the upstream 12-model pipeline are kept untouched; all remaining unshielded molecules enter the `votes` set.
2. **Complementary Spectral Consensus (`cons_guard.py`)**: For each unshielded molecule, complementary spectrum-to-fingerprint predictors (`Spec2FPNet` residual MLP, `DreaMS-NP`, `Spec2FPNetV3`, and held-out-scaffold spectral models) score the 25 candidates, are z-scored within the candidate list, and are aggregated into a single zero-mean, unit-scale consensus signal $s_i$.
3. **Unified Full-List Voting Across Ranks 1–25 (`spectral_vote.py`)**: All 25 positions—including Rank-1—compete under a single smooth scoring rule:

$$
\text{score}(i) = \frac{1}{4 + i} + 0.05 \cdot s_i, \quad i \in \{0, 1, \dots, 24\}
$$

Candidates are stably sorted in descending order of $\text{score}(i)$.

### Why Did Such a Simple Formula Achieve Our Highest Private LB Score (0.392)?

1. **Prior Decay Matched to MRR Geometry**:
   - At the top of the list ($i=0 \to 0.250$ vs. $i=1 \to 0.200$), the rank-prior gap is $0.050$, which implicitly requires a Rank-2 challenger to beat Rank-1 by at least **$+1.0\sigma$** in standardized spectral consensus to take over Rank-1 (and **$+1.67\sigma$** from Rank-3). This naturally protects strong leaders while correcting clear upstream errors.
   - Further down the list (e.g., $i=5 \to 0.111$ vs. $i=6 \to 0.100$, gap $0.011$), a modest $+0.22\sigma$ spectral advantage suffices to move up, efficiently capturing MRR@25 gains across ranks 2–25.
2. **Minimal Degrees of Freedom Against Private Shakeup**:
   - With only two smooth hyperparameters (offset `4.0` and signal weight `0.05`) and zero hard thresholds tuned to Public LB chemistry, the method has minimal variance under scaffold and acquisition shifts, delivering **0.392** on the Private LB (`+0.005` over `F5` and **`+0.022`** over the Rank-1-locked `0.370` baseline).

---

## Side-by-Side Comparison

| Dimension | `CASMI26 f5 bonds - Version 1` (Silver Medal) | `CASMI26 spectrum vote - Version 1` (Best Private) |
|---|---|---|
| **Public / Private MRR@25** | **0.533** / **0.387** (#226 / 7,275, +436 shakeup) | 0.529 / **0.392** |
| **Design Philosophy** | Multi-source physicochemical evidence + strict hierarchical gates | Single standardized spectral consensus + smooth rank prior |
| **Rank-1 Policy** | Replaced only when dual-family spectral, mass, subformula, and both PhysBreak branches agree | Full-list competition via $\frac{1}{4+i} + 0.05 s_i$ (implicit $\ge +1.0\sigma$ hurdle at Rank-2) |
| **Primary Edge** | 850k catalogue recall + calibrated mass + P2 dual-spectrum refs + PhysBreak cleavage | Zero hard thresholds, low variance, maximum robustness to Private LB shift |
| **Public–Private Trade-off** | Strong on both Public (`0.533`) and Private (`0.387`), ideal for selection | Slightly lower Public (`0.529`), highest Private generalization (`0.392`) |

**Key Takeaway**: Under severe Public-to-Private distribution shift in CASMI 2026, **allowing strong spectral consensus and physical bond-cleavage evidence to overturn Rank-1** was the decisive factor. In a two-submission selection, pairing **`F5`** (high-precision physicochemical gating + expanded recall) with **`spectrum-vote`** (low-variance full-list consensus) would have been the optimal hedge.

---

## Code Mapping

| File | Solution | Responsibility |
|---|---|---|
| [finish_rank.py](src/finish_rank.py) | `f5-bonds` | Orchestrates the 5-stage `f5-bonds` reranking pipeline |
| [calibrated_rank.py](src/calibrated_rank.py) | `f5-bonds` | 10-adduct batch drift estimation and soft mass penalty reranking |
| [structure_library.py](src/structure_library.py), [catalogue_rank.py](src/catalogue_rank.py) | `f5-bonds` | Merges main + P2 libraries (850,819 structures) and generates retrieval proposals |
| [retrieval_agreement.py](src/retrieval_agreement.py) | `f5-bonds` | 5-gate concordance check between retrieval proposals and spectral scorers |
| [library_vote.py](src/library_vote.py) | `f5-bonds` | P2 one-to-one peak matching (cosine + entropy) and dual-spectrum corroboration |
| [subformula.py](src/subformula.py) | `f5-bonds` | Valence/DBE-constrained subformula enumeration with $\pm 0.021\text{ Da}$ null discounting |
| [family_rank.py](src/family_rank.py), [paired_rank.py](src/paired_rank.py) | `f5-bonds` | Dual-family spectral standardization and 4-gate Rank-1 adjudication |
| [bond_rank.py](src/bond_rank.py) | `f5-bonds` | PhysBreak (`PhysBreakSetTransformer` + `LightGBM`) dual-branch cleavage scoring |
| [cons_guard.py](src/cons_guard.py) | Shared | `Spec2FPNet` / `DreaMS-NP` / `Spec2FPNetV3` inference and reference-match protection |
| [spectral_vote.py](src/spectral_vote.py) | `spectrum-vote` | Full-list $\frac{1}{4+i} + 0.05 s_i$ consensus voting |

## Environment & Acknowledgements

Python inference dependencies are listed in [requirements.txt](requirements.txt). Structure canonicalization and scoring use RDKit 2026.03.3; model weights and public spectral libraries are mounted separately on HPC and Kaggle.

- Public baselines: [Mizero Lucky Gall's 6-model fusion](https://www.kaggle.com/code/mizeroluckygall/casmi26-six-model-fusion-neural-rank-1-swap) and [12-model fusion](https://www.kaggle.com/code/mizeroluckygall/casmi26-twelve-model-rank-2-25-fusion)
- Cross-validation & training splits: [jnliang's training code & splits](https://www.kaggle.com/datasets/jnliang/casmi26-scorers-training-code)
- Bond cleavage & spectral libraries: [PhysBreak](https://www.kaggle.com/datasets/zjzdgrzh/casmi26-physbreak-isomer-v1), [P2 clean speclib](https://www.kaggle.com/datasets/oxfffs/casmi26-p2-clean-speclib), and [NP4](https://www.kaggle.com/datasets/c0nn1e/casmi26-spectrum-scorer-np4ens)
