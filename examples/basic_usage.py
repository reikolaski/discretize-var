'''Run RouwenhorstVAR to discretize a VAR(1) into a Markov chain. Returns:
    states      (n_states, dims)      each row is one Z vector
    transition  (n_states, n_states)  row-stochastic, row s = P(· | state s)
    stationary  (n_states,)           long-run probability of each state
'''

# Import packages
import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import norm, multivariate_normal
from discretize_var import RouwenhorstVAR

# Define VAR(1) process: Z_t = A Z_{t-1} + eps_t,   eps_t ~ N(M_eps, Sigma_eps)
A = np.array([[0.7, 0.2],
             [0.0, 0.6]])
M_eps = np.array([[1.0],
                 [2.0]])
Sigma_eps = np.array([[3.0, 1.0],
                     [1.0, 5.0]])
# Set desired grid points per vector element
N_list = [25, 25]

states, transition, stationary = RouwenhorstVAR(A, M_eps, Sigma_eps, N_list)

# Simulate a path from the Markov chain
T = 100_000
rng = np.random.default_rng(0)
path = np.empty(T, dtype=int)
s = rng.choice(len(states), p=stationary)
for t in range(T):
    path[t] = s
    s = rng.choice(len(states), p=transition[s])
z = states[path]

###################### DIAGNOSTICS ######################
# Compare properties of the simulated series, Markov chain, and VAR
dims = A.shape[0]
Mu_z = la.solve(np.identity(dims) - A, M_eps.flatten())
Sigma_z = solve_discrete_lyapunov(A, Sigma_eps)
sd = np.sqrt(np.diag(Sigma_z))

# from the simulated series
sim_mean = z.mean(axis=0)
sim_cov = np.cov(z, rowvar=False)
sim_acf1 = np.array([np.corrcoef(z[:-1, i], z[1:, i])[0, 1] for i in range(dims)])

# Markov chain
markov_mean = stationary @ states
centered = states - markov_mean
markov_cov = centered.T @ (stationary[:, None] * centered)
markov_acf1 = np.diag(
    centered.T @ (stationary[:, None] * (transition @ states - markov_mean))
) / np.diag(markov_cov)

# VAR
var_acf1 = np.diag(Sigma_z @ A.T) / np.diag(Sigma_z)

def correlation(C):
    return C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])

print(f'{"":16}{"simulated":>12}{"markov chain":>12}{"VAR":>12}')
for i in range(dims):
    print(f'{f"mean  Z{i + 1}":16}{sim_mean[i]:12.4f}{markov_mean[i]:12.4f}{Mu_z[i]:12.4f}')
for i in range(dims):
    print(f'{f"var   Z{i + 1}":16}{sim_cov[i, i]:12.4f}{markov_cov[i, i]:12.4f}{Sigma_z[i, i]:12.4f}')
print(f'{"corr  Z1,Z2":16}{correlation(sim_cov):12.4f}'
      f'{correlation(markov_cov):12.4f}{correlation(Sigma_z):12.4f}')
for i in range(dims):
    print(f'{f"acf(1) Z{i + 1}":16}{sim_acf1[i]:12.4f}{markov_acf1[i]:12.4f}{var_acf1[i]:12.4f}')


# Distribution and persistence of the simulated series
lags = np.arange(1, 11)
sim_acf = np.array([[np.corrcoef(z[:-k, i], z[k:, i])[0, 1] for i in range(dims)]
                    for k in lags])
var_acf = np.array([np.diag(Sigma_z @ la.matrix_power(A, k).T) / np.diag(Sigma_z)
                    for k in lags])

fig, axes = plt.subplots(1, dims + 1, figsize=(5 * (dims + 1), 4))

for i in range(dims):
    x = np.sort(z[:, i])[::50]                       # thinned; 100k points plots the same
    F = np.arange(1, T + 1)[::50] / T
    grid = np.linspace(Mu_z[i] - 4 * sd[i], Mu_z[i] + 4 * sd[i], 400)

    ax = axes[i]
    ax.plot(x, F, lw=2, label='simulated chain')
    ax.plot(grid, norm.cdf(grid, Mu_z[i], sd[i]), 'k--', lw=1.5, label='VAR (analytic)')
    ax.set(xlabel=f'$Z_{{{i + 1}}}$', ylabel='cumulative probability',
           title=f'Marginal CDF, component {i + 1}')
    ax.legend()

ax = axes[dims]
for i in range(dims):
    ax.plot(lags, var_acf[:, i], 'k--', lw=1.5)
    ax.plot(lags, sim_acf[:, i], 'o-', lw=1.5, label=f'$Z_{{{i + 1}}}$')
ax.set(xlabel='lag', ylabel='autocorrelation',
       title='Persistence: simulated (markers) vs. VAR (dashed)')
ax.legend()
fig.tight_layout()
plt.show()

# Heatmap of the stationary distribution
N0, N1 = N_list
X = states[:, 0].reshape(N0, N1)
Y = states[:, 1].reshape(N0, N1)
P = stationary.reshape(N0, N1)

fig, ax = plt.subplots(figsize=(4, 4))
mesh = ax.pcolormesh(X, Y, P, shading='nearest', cmap='viridis')
# overlay true stationary density
gx = np.linspace(X.min(), X.max(), 200)
gy = np.linspace(Y.min(), Y.max(), 200)
GX, GY = np.meshgrid(gx, gy)
density = multivariate_normal(Mu_z, Sigma_z).pdf(np.dstack([GX, GY]))
ax.contour(GX, GY, density, levels=6, colors='w', linewidths=1.0, alpha=0.8)
ax.set(xlabel='$Z_1$', ylabel='$Z_2$')
fig.tight_layout()
plt.show()
