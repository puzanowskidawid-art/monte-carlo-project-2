import numpy as np
from scipy.stats import norm, chi2

def chol_matrix(n):
    return np.tril(np.full((n, n), 1 / np.sqrt(n)))

def bm(n, R, rng):
    Z = rng.standard_normal((R, n))
    A = chol_matrix(n)
    return Z @ A.T

def gbm(B, S0, r, sigma2):
    n = B.shape[1]
    mu_star = r - sigma2 / 2
    sigma = np.sqrt(sigma2)
    t = np.linspace(1/n, 1, n)
    return S0*np.exp(mu_star * t + sigma * B)

def A(S, K, r, C):
    barrier = np.all(S < C, axis=1)
    return np.maximum(S[:, -1] - K, 0.0) * np.exp(-r) * barrier

def Black_Scholes(S0, r, sigma2, K):
    sigma = np.sqrt(sigma2)
    d1 = (np.log(S0 / K) + r + sigma2 / 2) / sigma
    d2 = d1 - sigma
    return S0*norm.cdf(d1) - K*np.exp(-r)*norm.cdf(d2)

def bm_stratified(n, R_i, i, m, rng):
    A = chol_matrix(n)
    X = rng.standard_normal((R_i, n))
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    U = rng.random(R_i)
    D = np.sqrt(chi2.ppf((i - 1)/m + U/m, df = n))
    Z = X * D[:, None]
    return Z @ A.T