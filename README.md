# AOCSA: Adaptive Opposition-based Crow Search Algorithm

Official Python implementation and experimental results for the paper:
**"AOCSA: Adaptive Opposition-based Crow Search Algorithm for Global Optimization"**

## Overview
**AOCSA** enhances the standard Crow Search Algorithm (CSA) by integrating:
1. **Effective-Horizon Linear Parameter Adaptation:** Dynamically adjusting flight length ($fl$) and awareness probability ($AP$) based on the effective iteration budget ($T_{\text{eff}}$).
2. **Dual Opposition-Based Learning (OBL):** Applied both during population initialization and probabilistically ($P_{\text{obl}} = 0.1$) during the search process to preserve population diversity.

## Repository Structure
* `aocsa_experiments.py`: Complete benchmark suite (F1–F13, $D=30$), baseline competitors (CSA, PSO, GWO, WOA, HHO), ablation configurations, Holm-Bonferroni corrected Wilcoxon signed-rank tests, and convergence plot generator.
* `results/tables.txt`: Formatted statistical summary tables (Mean ± Std, adjusted $p$-values, ablation study, and runtime).
* `results/raw_results.csv`: Raw error and runtime records across all 30 independent runs (`seed = 0..29`).
* `results/convergence_curves.jpg`: Convergence behavior comparison on selected unimodal and multimodal functions.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
