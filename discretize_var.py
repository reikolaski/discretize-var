'''Functions for discretizing VAR(1) processes following Gospodinov and Lkhagvasuren (2014).'''

import numpy as np
import numpy.linalg as la
from scipy.linalg import solve_discrete_lyapunov

# Define AR(1) discretization process
def RouwenhorstAR(rho, mu_eps, sigma2_eps, N):
    '''
    Rouwenhorst method for discretizing AR(1) process z = rho z + eps, eps is N(mu_eps,sigma_eps).
    1) First, defining zhat = z - mu_z, the above process is equivalent to zhat = rho zhat + ehat, ehat ~ N(0, sigma_eps).
    2) Use the algorithm in Kopecky and Suen (2010) to calculate the approximate Markov transition probabilities,
       then create zgrid as z = zhat + mu_z.
    '''
    if not -1 < rho < 1:
        raise ValueError(f'rho must lie in (-1, 1) for stationarity, got {rho}')
    if sigma2_eps <= 0:
        raise ValueError(f'sigma2_eps must be positive, got {sigma2_eps}')
    if N < 2:
        raise ValueError(f'N must be at least 2, got {N}')

    mu_z = mu_eps / (1 - rho)
    sigma_eps = np.sqrt(sigma2_eps)
    sigma_z = sigma_eps / np.sqrt(1 - rho**2)
    q = (rho + 1) / 2
    p = q
    eps = np.sqrt(N - 1) * sigma_z

    TransitionMatrix = np.array([[p, 1 - p], [1 - q, q]])
    for n in range(3, N + 1):
        P0, TransitionMatrix = TransitionMatrix, np.zeros((n, n))
        TransitionMatrix[:-1, :-1] += p * P0
        TransitionMatrix[:-1, 1:] += (1 - p) * P0
        TransitionMatrix[1:, :-1] += (1 - q) * P0
        TransitionMatrix[1:, 1:] += q * P0
        TransitionMatrix[1:-1, :] /= 2
    Zgrid = np.linspace(-eps, eps, N)

    check = np.max(np.abs(np.sum(TransitionMatrix, axis=1) - 1))
    if check > 1e-10:
        raise ValueError('error, rows do not sum to 1')

    TransitionMatrix = TransitionMatrix / np.sum(TransitionMatrix, axis=1, keepdims=True)
    Zgrid = Zgrid + mu_z
    eigvals, eigvecs = la.eig(TransitionMatrix.T)
    idx = np.argmin(np.abs(eigvals - 1))
    stationary_prob = np.abs(eigvecs[:, idx])
    stationary_prob /= np.sum(stationary_prob)
    stationary_mean = np.sum(Zgrid * stationary_prob)
    stationary_std = np.sqrt(np.sum((Zgrid - stationary_mean)**2 * stationary_prob))

    if np.linalg.norm([stationary_mean - mu_z, stationary_std - sigma_z]) > 1e-10:
        raise ValueError('Rouwenhorst not matching unconditional mean and variance')

    return Zgrid, TransitionMatrix, stationary_prob

# Define VAR(1) discretization process
def RouwenhorstVAR(A, M_eps, Sigma_eps, N_list, decomp='cholesky'):
    '''
    Rouwenhorst method for discretizing VAR(1) process Z = A Z + eps, eps is N(M_eps, Sigma_eps).
    1) First, defining Zhat = Z - M_z, the above process is equivalent to Zhat = A Zhat + ehat, ehat ~ N(0, Sigma_eps).
    2) Then, computing the eigenvalue decomposition of Sigma_eps = L Lambda L', where L is the matrix of eigenvectors 
       and Lambda is the diagonal matrix of eigenvalues.
       Defining Ztilde = L' Zhat, Atilde = L' A L, etilde = L' ehat, the process is equivalent to 
       Ztilde = Atilde Ztilde + etilde, etilde ~ N(0, Lambda).
    3) Use the algorithm in Gospodinov and Lkhagvasuren (2014) to calculate the approximate Markov transition probabilities
       for Ztilde. 
       a) For each element of Ztilde, calculate the grid and transition probabilities following Kopecky and Suen (2010).
       b) For each state (tuple of elements of Ztilde), interpolate to compute the transition probabilities for each component.
       c) Compute the full transition matrix for the joint distribution of Ztilde.
    4) Transform the states back to the original space: Z = L Ztilde + M_z.
    '''

    # Validate inputs
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f'A must be square, got shape {A.shape}')
    dims = A.shape[0]

    if np.max(np.abs(la.eigvals(A))) >= 1:
        raise ValueError('A must have spectral radius below 1 for stationarity')

    Sigma_eps = np.asarray(Sigma_eps, dtype=float)
    if Sigma_eps.shape != (dims, dims):
        raise ValueError(f'Sigma_eps must have shape {(dims, dims)}, got {Sigma_eps.shape}')
    if not np.allclose(Sigma_eps, Sigma_eps.T):
        raise ValueError('Sigma_eps must be symmetric')
    if np.min(la.eigvalsh(Sigma_eps)) <= 0:
        raise ValueError('Sigma_eps must be positive definite')

    # Get the number of grid points for each component
    if np.isscalar(N_list):
        N_list = [int(N_list)] * dims
    else:
        N_list = [int(n) for n in N_list]
        if len(N_list) != dims:
            raise ValueError(f'N_list must have {dims} entries to match A, got {len(N_list)}')
    if any(n < 2 for n in N_list):
        raise ValueError(f'each component needs at least 2 grid points, got {N_list}')

    # Mean of the VAR(1) process
    I = np.identity(dims)
    M_z = la.inv(I - A) @ M_eps
    if decomp == 'eigen':
        # Eigenvalue decomposition Sigma_eps = L Lambda L'
        Lambda, L = la.eigh(Sigma_eps)
        Lambda = np.diag(Lambda)
        # Transform the coefficient matrix to the new space
        Atilde = L.T @ A @ L
        # Compute the covariance matrix of the transformed process
        Sigma_z = solve_discrete_lyapunov(Atilde, Lambda) # A, Sigma_eps
    elif decomp == 'cholesky':
        # Cholesky decomposition Sigma_eps = H H'
        H = la.cholesky(Sigma_eps)
        # SVD decomposition H = L Gamma U'
        L, G, UT = la.svd(H)
        Lambda = np.diag(G**2)
        # Transform the coefficient matrix to the new space
        Atilde = L.T @ A @ L
        # Compute the covariance matrix of the transformed process
        Sigma_z = solve_discrete_lyapunov(Atilde, Lambda) # A, Sigma_eps
    else:
        raise ValueError('invalid decomposition')

    # For each element of Ztilde, calculate the grid, transition matrix, and stationary probabilities
    Ztildegrids_i = [None] * dims
    TransitionMatrix_i = [None] * dims
    stationary_prob_i = [None] * dims
    for i in range(dims):
        N_i = N_list[i]
        rhotilde = np.sqrt(1 - Lambda[i, i] / Sigma_z[i, i])
        Ztildegrids_i[i], TransitionMatrix_i[i], stationary_prob_i[i] = RouwenhorstAR(rhotilde, 0, Lambda[i, i], N_i)
    
    # For each joint state n = (n_0, ..., n_{dims-1}), find the bracketing grid points for each
    # component and interpolate to get that component's transition probabilities.
    # TransitionMatrix[d][n + (m,)] is the probability that component d moves to grid point m
    # given that the current joint state is n.
    rhotilde = np.array([np.sqrt(1 - Lambda[i, i] / Sigma_z[i, i]) for i in range(dims)])
    scaled_grids = [rhotilde[i] * Ztildegrids_i[i] for i in range(dims)]
    TransitionMatrix = [np.zeros(tuple(N_list) + (N_list[i],)) for i in range(dims)]
    for n in np.ndindex(*N_list):
        # Point of Ztilde implied by the joint state index n
        z = np.array([Ztildegrids_i[d][n[d]] for d in range(dims)])
        for i in range(dims):
            # Conditional mean of component i given the joint state
            mu = Atilde[i] @ z
            g = scaled_grids[i]
            # Index of the largest grid point at or below mu, clipped so k and k+1 are both
            # valid; a conditional mean outside the grid falls back to the nearest endpoint
            k = int(np.clip(np.searchsorted(g, mu) - 1, 0, N_list[i] - 2))
            denom = g[k+1] - g[k]
            p = 1.0 if denom == 0 else float(np.clip((g[k+1] - mu) / denom, 0.0, 1.0))
            TransitionMatrix[i][n] = p * TransitionMatrix_i[i][k, :] + (1 - p) * TransitionMatrix_i[i][k+1, :]
    
    # Transform the states back to the original space: Z = L Ztilde + M_z.
    # Row s of Ztilde_states is the Ztilde vector for joint state s, ordered so that
    # s = np.ravel_multi_index(n, N_list) (C order: last component varies fastest).
    mesh = np.meshgrid(*Ztildegrids_i, indexing='ij')
    Ztilde_states = np.stack([m.ravel() for m in mesh], axis=1)
    states = Ztilde_states @ L.T + np.asarray(M_z).reshape(1, dims)

    # Compute the full transition matrix for the joint distribution. Components are
    # conditionally independent given the current joint state, so the row for state n is the
    # outer product of the dims conditional marginals, flattened in C order.
    n_states = int(np.prod(N_list))
    FullTransitionMatrix = np.zeros((n_states, n_states))
    for s, n in enumerate(np.ndindex(*N_list)):
        probs = TransitionMatrix[0][n]
        for d in range(1, dims):
            probs = np.multiply.outer(probs, TransitionMatrix[d][n])
        FullTransitionMatrix[s, :] = probs.ravel()
    row_error = np.max(np.abs(np.sum(FullTransitionMatrix, axis=1) - 1))
    if row_error > 1e-10:
        raise RuntimeError(f'transition rows deviate from 1 by {row_error:.2e}')

    # Compute the stationary distribution
    eigvals, eigvecs = la.eig(FullTransitionMatrix.T)
    idx = np.argmin(np.abs(eigvals - 1))
    stationary_prob = np.abs(eigvecs[:, idx])
    stationary_prob /= np.sum(stationary_prob)
    if abs(np.sum(stationary_prob) - 1) > 1e-6:
        raise RuntimeError('stationary distribution does not sum to 1')

    stationary_mean = np.sum(states * stationary_prob[:, np.newaxis], axis=0)
    stationary_std = np.sqrt(np.sum((states - stationary_mean)**2 * stationary_prob[:, np.newaxis], axis=0))

    return states, FullTransitionMatrix, stationary_prob