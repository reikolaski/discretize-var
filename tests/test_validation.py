'''Check that bad arguments raise.'''

import numpy as np
import pytest

from discretize_var import RouwenhorstAR, RouwenhorstVAR

A_OK = np.array([[0.7, 0.0], [0.0, 0.6]])
M_OK = np.array([[1.0], [2.0]])
S_OK = np.array([[3.0, 1.0], [1.0, 5.0]])


@pytest.mark.parametrize('rho', [1.0, 1.5, -1.0, -2.0])
def test_ar_rejects_nonstationary_rho(rho):
    '''Regression: rho outside (-1, 1) used to return all-NaN silently.'''
    with pytest.raises(ValueError):
        RouwenhorstAR(rho, 0.0, 1.0, 7)


@pytest.mark.parametrize('sigma2', [0.0, -1.0])
def test_ar_rejects_nonpositive_variance(sigma2):
    '''Regression: negative variance used to return all-NaN silently.'''
    with pytest.raises(ValueError):
        RouwenhorstAR(0.5, 0.0, sigma2, 7)


@pytest.mark.parametrize('n', [0, 1])
def test_ar_rejects_tiny_grid(n):
    with pytest.raises(ValueError):
        RouwenhorstAR(0.5, 0.0, 1.0, n)


def test_ar_output_is_finite():
    grid, transition, stationary = RouwenhorstAR(0.5, 0.0, 1.0, 9)
    assert np.all(np.isfinite(grid))
    assert np.all(np.isfinite(transition))
    assert np.all(np.isfinite(stationary))


@pytest.mark.parametrize('A', [
    np.array([[1.2, 0.0], [0.0, 0.6]]),
    np.array([[1.0, 0.0], [0.0, 0.6]]),
])
def test_var_rejects_nonstationary_A(A):
    with pytest.raises(ValueError):
        RouwenhorstVAR(A, M_OK, S_OK, [7, 7])


def test_var_rejects_asymmetric_sigma():
    '''Regression: the upper triangle of Sigma_eps used to be ignored.'''
    with pytest.raises(ValueError):
        RouwenhorstVAR(A_OK, M_OK, np.array([[3.0, 1.0], [2.0, 5.0]]), [7, 7])


def test_var_rejects_singular_sigma():
    with pytest.raises(ValueError):
        RouwenhorstVAR(A_OK, M_OK, np.array([[3.0, 3.0], [3.0, 3.0]]), [7, 7])


def test_var_rejects_wrong_length_N_list():
    with pytest.raises(ValueError):
        RouwenhorstVAR(A_OK, M_OK, S_OK, [7, 7, 7])


def test_var_rejects_tiny_grid():
    with pytest.raises(ValueError):
        RouwenhorstVAR(A_OK, M_OK, S_OK, [1, 7])


def test_var_rejects_unknown_decomp():
    with pytest.raises(ValueError):
        RouwenhorstVAR(A_OK, M_OK, S_OK, [7, 7], decomp='bogus')
