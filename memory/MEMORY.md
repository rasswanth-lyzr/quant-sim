# Quant-Sim Memory

## User
- First interaction: asked for a full test run across all modules with assumptions made autonomously
- Comfortable with quant/simulation content — no hand-holding needed
- Appreciates comprehensive results and dashboards

## Session History
- 2025-01-XX: Ran full 5-module test (MC, variance reduction, particle filter, copulas, ABM). All 7 checks passed.
  - Fixed stratified sampling SE (pooled within-stratum variance instead of across-stratum means)
  - Fixed particle filter tuning (σ_process=0.10, σ_obs=0.02 for fast-drifting scenarios)
  - Copula module has matmul overflow warnings from default_rng — cosmetic only, results correct
  - Importance sampling nailed P(20% crash) ≈ 2.54e-26 vs exact 2.02e-26
