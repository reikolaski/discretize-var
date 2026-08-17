# discretize-var

Discretize VAR(1) processes into finite-state Markov chains using the Rouwenhorst method.

Implements the moment-matching approach of Gospodinov and Lkhagvasuren (2014), which extends Rouwenhorst (1995) from AR(1) processes to vector autoregressions, applying the construction of Kopecky and Suen (2010) to each component.

## Installation

```bash
git clone https://github.com/reikolaski/discretize-var
cd discretize-var
pip install -e .
```

## Quick start

```python
import numpy as np
from discretize_var import RouwenhorstVAR

# Z_t = A Z_{t-1} + eps_t,   eps_t ~ N(M_eps, Sigma_eps)
A = np.array([[0.7, 0.2],
              [0.0, 0.6]])
M_eps = np.array([[1.0],
                  [2.0]])
Sigma_eps = np.array([[3.0, 1.0],
                      [1.0, 5.0]])

states, transition, stationary = RouwenhorstVAR(A, M_eps, Sigma_eps, [25, 25])
```

## API

### `RouwenhorstVAR(A, M_eps, Sigma_eps, N_list, decomp='cholesky')`

| Argument | Description |
|---|---|
| `A` | `(dims, dims)` coefficient matrix. Spectral radius must be below 1. |
| `M_eps` | Innovation mean, `(dims,)` or `(dims, 1)`. |
| `Sigma_eps` | `(dims, dims)` innovation covariance. Symmetric positive definite. |
| `N_list` | Grid points per component: an int applied to all, or one per component. Minimum 2. |
| `decomp` | `'cholesky'` (default) or `'eigen'` |

Returns `(states, transition, stationary)`:

| Return | Shape | Description |
|---|---|---|
| `states` | `(n_states, dims)` | Each row is one Z vector. |
| `transition` | `(n_states, n_states)` | Row-stochastic; row `s` is P(· \| state `s`). |
| `stationary` | `(n_states,)` | Stationary probability of each state. |

where `n_states = prod(N_list)`.

### `RouwenhorstAR(rho, mu_eps, sigma2_eps, N)`

Discretizes the scalar process `z_t = rho z_{t-1} + eps_t`, `eps_t ~ N(mu_eps, sigma2_eps)`. Requires `-1 < rho < 1`, `sigma2_eps > 0`, `N >= 2`. Returns `(grid, transition, stationary)` with shapes `(N,)`, `(N, N)`, `(N,)`. The chain matches the unconditional mean and variance of the continuous process exactly.

## State ordering

Row `s` of `states` corresponds to the per-component grid indices `np.unravel_index(s, N_list)` — C order, so the last component varies fastest. The three return values share that index: `states[s]`, `transition[s]` and `stationary[s]` all describe the same state.

## Accuracy

The Markov chain matches the unconditional mean and approximates the covariance and distribution with error that falls as the grid refines.

| Variables | Points per component | States | Mean error | Covariance error | Transition matrix | Time |
|---|---|---|---|---|---|---|
| 2 | 9 | 81 | 3.6e-15 | 4.29% | 0.1 MB | 0.01s |
| 2 | 15 | 225 | 2.7e-15 | 2.71% | 0.4 MB | 0.02s |
| 2 | 25 | 625 | 5.3e-15 | 1.62% | 3.1 MB | 0.25s |
| 2 | 41 | 1,681 | 1.3e-14 | 0.99% | 22.6 MB | 3.29s |
| 3 | 11 | 1,331 | 8.9e-15 | 4.73% | 14.2 MB | 1.11s |
| 3 | 13 | 2,197 | 2.0e-14 | 4.18% | 38.6 MB | 3.70s |
| 4 | 7 | 2,401 | 2.1e-14 | 6.41% | 46.1 MB | 5.50s |

`RouwenhorstVAR` works best on low-dimensional vector processes, since the transition matrix is size `prod(N_list) x prod(N_list)`. 

## Examples

`examples/basic_usage.py` discretizes a 2-D VAR, simulates from the chain, and compares the simulated series against the analytic VAR moments, marginal CDFs and autocorrelations.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## References

Gospodinov, N. and D. Lkhagvasuren (2014). "A Moment-matching Method for Approximating Vector Autoregressive Processes by Finite-state Markov Chains." *Journal of Applied Econometrics* 29(5), 843–859.

Kopecky, K. A. and R. M. H. Suen (2010). "Finite State Markov-chain Approximations to Highly Persistent Processes." *Review of Economic Dynamics* 13(3), 701–714.

Rouwenhorst, K. G. (1995). "Asset Pricing Implications of Equilibrium Business Cycle Models." In T. F. Cooley (ed.), *Frontiers of Business Cycle Research*, Princeton University Press, 294–330.

Tauchen, G. (1986). "Finite State Markov-chain Approximations to Univariate and Vector
Autoregressions." *Economics Letters* 20(2), 177–181.