# Project Knowledge — Single-Insurer HJB / MFG Reinsurance

## Overview

Stochastic-control model for optimal catastrophe reinsurance.  A single insurer
(or a mean-field population of insurers) maximises a risk-adjusted objective by
choosing a hedge ratio `u ∈ [0, 1]` subject to a HJB PDE.  The loss process
has Lévy (Pareto-distributed) jumps.

State space:
- `x` – capital-to-premium ratio  
- `y` – demand-surge level (Ornstein-Uhlenbeck)  
- `t` – time (solved backward from terminal condition)

Control: `u` – fraction of losses ceded to reinsurer.

## Directory Layout

```
project/
  src/                   # Core numerical library
    params.py            # Params dataclass + factory functions
    grids.py             # GridParams + make_grid()
    levy.py              # Lévy quadrature utilities
    hjb_operator.py      # Sparse HJB operator construction
    policy_iteration.py  # Howard's policy iteration solver
    mc.py                # Monte Carlo simulation (P_weak)
    diagnostics.py       # Residual / M-matrix / quadrature checks  ← implemented
    reporting.py         # Table / plot / RESULTS.md generation       ← implemented
  exp/
    experiments_single.py  # exp_1: all single-insurer experiments    ← implemented
  results/               # Auto-generated CSV / PNG / RESULTS.md
  data/
  tests/
```

## Module APIs (assumed by experiments_single.py)

### params
```python
params.table1_baseline()            -> Params   # chi≈0, degenerate
params.adjusted_benchmark(**kwargs) -> Params   # chi=0.04, λJ=0.30, z_min=0.05, ω=4
```
`Params` attributes: `alpha`, `chi`, `lambda_J`, `z_min`, `omega`, `kappa`,
`sigma_X`, `sigma_I`, `T`, `beta` (discount), `rho`, `mu_X`.

### grids
```python
x_arr, y_arr, t_arr, gp = grids.make_grid(p, mode='MEDIUM')
```
`gp` attributes: `Nx`, `Ny`, `Nt`, `dx`, `dy`, `dt`, `x_min`, `x_max`, `y_min`, `y_max`.

### policy_iteration
```python
V, u_policy = policy_iteration.solve_hjb(p, gp, x_arr, y_arr, u_grid)
# V       shape (Nt, Nx, Ny)  – float, value function at every time step
# u_policy shape (Nt, Nx, Ny) – float, control values from u_grid
# V[0] and u_policy[0] are the t=0 slices
```

### mc
```python
result = mc.run_mc(p, x0, y0, u_policy_func, n_paths=5000)
# result['P_weak'] : float
```

### levy
```python
nodes, weights = levy.gauss_legendre_nodes_weights(n, a, b)
```

## Key Conventions

- **Grid modes**: `COARSE` (Nu=11), `MEDIUM` (Nu=21), `FINE` (Nu=41).  
  `u_grid = np.linspace(0.0, 1.0, Nu)`.
- **Benchmark states**: `x ∈ {0.40, 1.00, 1.60}`, `y ∈ {-0.20, 0, 0.20, 0.40}`.
- **Reference state** for MC / static gain: `(x0, y0) = (1.0, 0.0)`.
- **Degeneracy** condition: `max u*(0,x,y) < 0.10` at benchmark states.
- All output files go to `results/`.  Call `_ensure_results()` before writing.
- MC is optional; wrap calls in `_run_mc_safe()` to return `NaN` gracefully.

## Experiment Sequence (run_all_single_insurer_experiments)

1. Table 1 – baseline degeneracy (chi=0, expect u*≈0)
2. Table 2 – adjusted benchmark hedge ratios (chi=0.04 etc.)
3. Table 3 – V(0,1,y) independent-insurer values
4. Comparative statics (6 parameter sweeps, one HJB solve per point)
5. Dynamic-vs-static gain G = 100*(J_static−J_dyn)/|J_static|
6. Hedge elasticity ∂u*/∂y via central finite differences
7. Diagnostics (M-matrix check, quadrature error)
8. 2×2 summary plot
9. RESULTS.md

## Implemented Modules (src/)

### params.py  (250 lines)
- `BaselineParams` dataclass: all 20 Table-1 fields with defaults.
- `BenchmarkParams(BaselineParams)`: overrides chi=0.04, lambda_J=0.30, z_min=0.05, omega=4.0.
- `MFGParams(BenchmarkParams)`: adds gamma_D=0.25, gamma_S=0.50.
- `GridParams`: Nt/Nx/Ny/Nu/Nz/z_max + class methods `.fast()/.medium()/.paper()`.
- `get_grid_params(mode)`: case-insensitive, raises ValueError on bad mode.
- `make_benchmark_params(**overrides)`: uses `dataclasses.replace`.
- `ModelParams = Union[BaselineParams, BenchmarkParams, MFGParams]` type alias.

### grids.py  (106 lines)
- `build_state_grid(p, gp)`: x∈[-1,3] (Nx), y∈[-0.75,0.75] (Ny), t∈[0,T] (Nt+1), u∈[0,2] (Nu+1), all float64.
- `build_2d_indices(Nx, Ny)`: returns (flat_to_2d shape (Nx*Ny,2), idx_2d_to_flat shape (Nx,Ny)) int64 arrays, row-major.

### levy.py  (318 lines)
- `levy_density(z, p)`: ν(z) = λ_J·α·z_min^α·z^{-1-α}·exp(-τ_J·(z-z_min)).
- `build_jump_quadrature(p, gp)`: GL nodes on [z_min,z_max], sorted ascending; weights = GL_w × Jacobian × ν(z). Returns (z_nodes, weights) both positive.
- `compute_lambda_nu`, `compute_A_p`: simple summations.
- `h_func(u, gamma=1.0)`: exp(-γu). `compute_tilde_ell(y,u,A1)`: exp(y)·h(u)·A1.
- `compute_Lambda_p(y, u, A_p_values, gamma)`: vectorised for p=1..len(A_p).
- `sample_mark_ar(n, p, rng)`: AR with Pareto proposal, batch over-sampling.
- `verify_Lambda_p_monotone_y`: raises AssertionError if not monotone.
- **Key numerical fact**: A2 < A1 is expected for z_min=0.05, alpha=1.71 (mass concentrated at z<1).

### severity_families.py  (613 lines)
- Abstract `SeverityFamily`: pdf/cdf/ppf/sample/quadrature_weights/compute_moments.
- `TemperedParetoFamily(alpha, z_min, tau_J, lambda_nu)`: lambda_nu plays role of λ_J.  CDF table built at init via logspace grid + scipy cumtrapz + interp1d. quadrature_weights returns raw ν(z) (not normalised to domain).
- `LognormalFamily(sigma_ln, q95_target, lambda_nu)`: mu = log(q95) - sigma*Φ^{-1}(0.95). quadrature_weights normalises by CDF mass over provided node range so ∫ρ dz = λ_ν exactly on that domain.
- `WeibullFamily(k, q95_target, lambda_nu)`: lambda_w = q95/(-log(0.05))^{1/k}. Same normalisation in quadrature_weights.
- **Important**: quadrature_weights for LN and WB divides by (CDF(z_max)-CDF(z_min)) of z_nodes, making the integral = lambda_nu regardless of where z_min sits relative to the distribution's support.
- `match_q95(baseline_family, z_max, n_points)`: trapz on linspace, normalised CDF, linear interpolation for quantile.
- `create_severity_family(name, params, q95_target, lambda_nu)`: name is case+hyphen normalised.
- `compute_moments` uses np.trapz on sorted z_nodes.

## Diagnostics Notes

- `compute_hjb_residual`: pure central-difference reconstruction of the
  discrete HJB equation; compare `(V−V_next)/dt` vs `L_u V + f − δV`.
- `check_monotone_coefficients`: diffusion coefficients are always ≥ 0;
  raw drift minima are reported so callers can detect missing upwinding.
- `compute_grid_error`: relative formula `|Q_fine−Q_coarse|/(1+|Q_fine|)`.
- `compute_lambda_nu_quadrature_error`: GL nodes vs 1000-point midpoint rule
  on the same interval [z_min, z_max].
