'''Generate the benchmark table in README.md.
'''

import time
import numpy as np
import numpy.linalg as la
from scipy.linalg import solve_discrete_lyapunov
from discretize_var import RouwenhorstVAR

# (variables, grid points per component)
CASES = [(2, 9), (2, 15), (2, 25), (2, 41), (3, 11), (3, 13), (4, 7)]

HEADER = ['Variables', 'Points per component', 'States', 'Mean error',
          'Covariance error', 'Transition matrix', 'Time']


def benchmark_var(dims):
    '''Benchmark process of a given dimension.
    '''
    A = np.diag(np.linspace(0.7, 0.6, dims))
    A[0, 1] = 0.2
    M_eps = np.arange(1, dims + 1, dtype=float).reshape(-1, 1)
    Sigma_eps = np.ones((dims, dims)) + np.diag(np.linspace(3.0, 5.0, dims) - 1.0)
    return A, M_eps, Sigma_eps


def true_moments(A, M_eps, Sigma_eps):
    '''Stationary mean and covariance of the continuous VAR(1).'''
    mean = la.solve(np.identity(A.shape[0]) - A, np.asarray(M_eps).reshape(-1))
    return mean, solve_discrete_lyapunov(A, Sigma_eps)


def chain_moments(states, stationary):
    '''Mean and covariance of the stationary distribution of the markov chain.'''
    mean = stationary @ states
    centered = states - mean
    return mean, centered.T @ (stationary[:, None] * centered)


def benchmark(dims, n):
    '''Accuracy against VAR moments, memory, and runtime.'''
    A, M_eps, Sigma_eps = benchmark_var(dims)
    true_mean, true_cov = true_moments(A, M_eps, Sigma_eps)

    start = time.perf_counter()
    states, transition, stationary = RouwenhorstVAR(A, M_eps, Sigma_eps, [n] * dims)
    elapsed = time.perf_counter() - start

    mean, cov = chain_moments(states, stationary)
    return (
        f'{dims}',
        f'{n}',
        f'{len(states):,}',
        f'{np.abs(mean - true_mean).max():.1e}',
        f'{np.abs(cov / true_cov - 1).max():.2%}',
        f'{transition.nbytes / 1e6:.1f} MB',
        f'{elapsed:.2f}s',
    )


def print_markdown(header, rows):
    print('| ' + ' | '.join(header) + ' |')
    print('|' + '---|' * len(header))
    for row in rows:
        print('| ' + ' | '.join(row) + ' |')


if __name__ == '__main__':
    print_markdown(HEADER, [benchmark(dims, n) for dims, n in CASES])
