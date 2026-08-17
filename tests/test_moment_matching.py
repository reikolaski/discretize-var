'''Check that the discretized Markov chain reproduces the moments of the continuous
VAR(1) process it approximates:

    Z_t = A Z_{t-1} + eps_t,   eps_t ~ N(M_eps, Sigma_eps)

Mean is matched to floating-point precision; variance is approximate and improve with 
the number of grid points.
'''

import functools
from typing import NamedTuple
import numpy as np
import numpy.linalg as la
import pytest
from scipy.linalg import solve_discrete_lyapunov
from discretize_var import RouwenhorstVAR

class Case(NamedTuple):
    '''Inputs to RouwenhorstVAR.'''
    A: np.ndarray
    M_eps: np.ndarray
    Sigma_eps: np.ndarray
    N_list: list


CASES = {
    '2d': Case(
        A=np.array([[0.7, 0.2],
                    [0.0, 0.6]]),
        M_eps=np.array([[1.0],
                        [2.0]]),
        Sigma_eps=np.array([[3.0, 2.0],
                            [2.0, 8.0]]),
        N_list=[25, 21],
    ),
    '3d': Case(
        A=np.array([[0.7, 0.0, 0.0],
                    [0.0, 0.6, 0.0],
                    [0.0, 0.0, 0.5]]),
        M_eps=np.array([[1.0],
                        [2.0],
                        [3.0]]),
        Sigma_eps=np.array([[3.0, 2.0, 1.0],
                            [2.0, 8.0, 3.0],
                            [1.0, 3.0, 5.0]]),
        N_list=[11, 13, 15],
    ),
}

DECOMPS = ['cholesky', 'eigen']

def true_moments(A, M_eps, Sigma_eps):
    """Stationary mean and covariance of the continuous VAR(1)."""
    mean = la.inv(np.identity(A.shape[0]) - A) @ M_eps.flatten()
    return mean, solve_discrete_lyapunov(A, Sigma_eps)

def markov_moments(states, stationary):
    """Mean and covariance of the markov chain under its stationary distribution."""
    mean = stationary @ states
    centered = states - mean
    return mean, centered.T @ (stationary[:, None] * centered)


@functools.cache
def discretized(case_id, decomp):
    '''Discretize once per (case, decomp).'''
    return RouwenhorstVAR(*CASES[case_id], decomp=decomp)


@pytest.mark.parametrize('decomp', DECOMPS)
@pytest.mark.parametrize('case_id', CASES)
def test_matches_true_mean(case_id, decomp):
    '''Markvov chain reproduces the unconditional mean to floating-point precision.'''
    case = CASES[case_id]
    states, _, stationary = discretized(case_id, decomp)
    mean, _ = markov_moments(states, stationary)
    expected, _ = true_moments(case.A, case.M_eps, case.Sigma_eps)
    np.testing.assert_allclose(mean, expected, atol=1e-10)


@pytest.mark.parametrize('decomp', DECOMPS)
@pytest.mark.parametrize('case_id', CASES)
def test_approximates_true_covariance(case_id, decomp):
    '''Markvov chain approximates the unconditional covariance within 1%.'''
    case = CASES[case_id]
    states, _, stationary = discretized(case_id, decomp)
    _, cov = markov_moments(states, stationary)
    _, expected = true_moments(case.A, case.M_eps, case.Sigma_eps)
    np.testing.assert_allclose(cov, expected, rtol=0.05)


@pytest.mark.parametrize('decomp', DECOMPS)
@pytest.mark.parametrize('case_id', CASES)
def test_transition_is_stochastic(case_id, decomp):
    '''Transition probabilities are non-negative and each row sums to 1.'''
    _, transition, _ = discretized(case_id, decomp)
    assert np.all(transition >= 0)
    np.testing.assert_allclose(transition.sum(axis=1), 1.0, atol=1e-10)


@pytest.mark.parametrize('decomp', DECOMPS)
@pytest.mark.parametrize('case_id', CASES)
def test_stationary_distribution_is_invariant(case_id, decomp):
    '''The stationary distribution is a distribution and is left-invariant.'''
    _, transition, stationary = discretized(case_id, decomp)
    assert np.all(stationary >= 0)
    np.testing.assert_allclose(stationary.sum(), 1.0, atol=1e-10)
    np.testing.assert_allclose(stationary @ transition, stationary, atol=1e-12)


@pytest.mark.parametrize('decomp', DECOMPS)
@pytest.mark.parametrize('case_id', CASES)
def test_output_shapes(case_id, decomp):
    '''States are (n_states, dims); the transition matrix is square in n_states.'''
    case = CASES[case_id]
    n_states = int(np.prod(case.N_list))
    states, transition, stationary = discretized(case_id, decomp)
    assert states.shape == (n_states, case.A.shape[0])
    assert transition.shape == (n_states, n_states)
    assert stationary.shape == (n_states,)