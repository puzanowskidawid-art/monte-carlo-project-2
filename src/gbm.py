import numpy as np
from scipy.stats import norm

def bm(n, R, rng):
    Z = rng.standard_normal((R, n))
    A = np.tril(np.full((n, n), 1 / np.sqrt(n)))
    return Z @ A.T

def gbm(n, R, S0, r, sigma2, rng):
    mu_star = r - sigma2 / 2
    sigma = np.sqrt(sigma2)
    t = np.linspace(1/n, 1, n)
    B = bm(n, R, rng)
    return S0*np.exp(mu_star * t + sigma * B)

def A(S, K, r, C):
    barrier = np.all(S < C, axis=1)
    return np.maximum(S[:, -1] - K, 0.0) * np.exp(-r) * barrier

def Black_Scholes(S0, r, sigma2, K):
    sigma = np.sqrt(sigma2)
    d1 = (np.log(S0 / K) + r + sigma2 / 2) / sigma
    d2 = d1 - sigma
    return S0*norm.cdf(d1) - K*np.exp(-r)*norm.cdf(d2)