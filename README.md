# Single-Insurer HJB Reproduction and Comparative Statics for Dynamic Physical Catastrophe Hedging

Numerical reproduction of the catastrophe insurer's stochastic control problem with control-dependent Lévy jump losses and stochastic replacement-cost state Y.  Three experiments are implemented:

| ID | Title |
|----|-------|
| exp_1 | Single-Insurer HJB – baseline degeneracy, adjusted benchmark, comparative statics |
| exp_2 | Mean Field Game equilibrium – backward HJB + forward Kolmogorov fixed-point |
| exp_3 | Heavy-tail severity robustness – tempered Pareto vs lognormal vs Weibull |

---

## Repository structure

```
.
├── data/                   # placeholder (no empirical data required)
├── src/
│   ├── params.py           # calibration dataclasses (BenchmarkParams, MFGParams, GridParams)
│   ├── grids.py            # state / control / jump grid construction
│   ├── levy.py             # tempered-Pareto intensity, A_p moments, quadrature, sampling
│   ├── hjb_operator.py     # monotone upwind + nonlocal HJB operator assembly
│   ├── policy_iteration.py # Howard policy-iteration backward HJB solver (solve_hjb)
│   ├── forward_kolmogorov.py # adjoint forward propagation, MFG moment computation
│   ├── mfg_solver.py       # MFG fixed-point loop (solve_mfg)
│   ├── mc.py               # Monte Carlo path simulation (OU, jumps, feedback policy)
│   ├── severity_families.py # pluggable severity family interface (TP, Lognormal, Weibull)
│   ├── diagnostics.py      # HJB residual, grid-error, quadrature diagnostics
│   └── reporting.py        # tabulation and matplotlib plotting helpers
├── exp/
│   ├── experiments_single.py  # exp_1 – Table 1/2/3, comparative statics, MC validation
│   ├── experiments_mfg.py     # exp_2 – MFG equilibrium, systemic metrics, sweeps
│   ├── experiments_severity.py # exp_3 – severity-family robustness study
│   └── run_all.py             # orchestrate all experiments sequentially
├── tests/                  # pytest suite (194 tests, all passing)
│   ├── conftest.py
│   ├── test_grids.py
│   ├── test_levy.py
│   ├── test_hjb_operator.py
│   ├── test_policy_iteration.py
│   ├── test_forward_kolmogorov.py
│   ├── test_mfg_solver.py
│   ├── test_mc_runner.py
│   ├── test_diagnostics.py
│   └── test_severity_families.py
└── results/
    ├── RESULTS.md
    ├── table1_baseline.csv   # baseline degeneracy (near-zero hedge)
    ├── table2_hedges.csv     # adjusted-benchmark optimal hedge u*(0,x,y)
    └── table3_independent.csv # independent-control value V(0,1,y)
```

---

## Quick start

```bash
# Install (all dependencies already present in the Docker image)
cd /workspace/project
export PYTHONPATH=src

# Run the full test suite
pytest tests/ -v

# Run all experiments (produces results/)
python exp/run_all.py
```

No empirical market data or API keys are required — all inputs are model parameters and synthetic stochastic draws.

---

## Methodology summary

### Model primitives
- **Replacement-cost state** `Y` follows an OU process: `dY = κ(ϑ−Y)dt + σ_I dW^I`
- **Insurer surplus** `X` follows: `dX = b(X,Y,u)dt + σ_X dW^X − ∫ e^Y z e^{−γu} Ñ(dt,dz)`
- **Physical hedge** `u ∈ [0,2]` reduces loss severity via `h(u)=exp(−γu)`; it does not alter jump frequency.
- **Catastrophe mark law** is tempered Pareto: `ν(dz) = λ_J α z_min^α z^{−1−α} exp(−τ_J(z−z_min)) dz`

### HJB solver (exp_1)
1. Tensor grid `(t,x,y)` with upwind finite differences in `x` and centred differences in `y`.
2. Nonlocal jump integral approximated by positive-weight Gauss-Legendre quadrature on `[z_min, z_max]`; jump shifts in `x` are handled by monotone linear interpolation with boundary clamping.
3. Howard policy iteration: fixed-policy implicit linear solve (SciPy sparse BiCGSTAB) → discrete argmin over `U_Δ` → repeat until max policy change < `1e-7`.

### MFG solver (exp_2)
Damped fixed-point: backward HJB best-response → forward Kolmogorov (adjoint) propagation → damped update `m ← (1−ω)m + ω m̂` until flow residual < `1e-6`.

### Severity robustness (exp_3)
Tempered Pareto baseline is compared against lognormal (`σ_ln=1.0`) and Weibull (`k=0.8`) families, both calibrated to match the baseline conditional 95th percentile; total jump intensity `λ_ν` is held fixed across families.

---

## Key bug fixes applied

| File | Fix |
|------|-----|
| `src/policy_iteration.py` | `solve_hjb` with `store_full=False` read uninitialised `V[n+1]` on backward steps after n=Nt−1. Fix: always write `V[n] = V_curr` inside the loop (memory already fully allocated; no extra cost). |
| `tests/test_diagnostics.py` | `test_small_for_fine_quadrature` compared GL-vs-midpoint discrepancy monotonically in Nz, which is not guaranteed. Replaced with absolute-threshold assertion (< 0.10). |
