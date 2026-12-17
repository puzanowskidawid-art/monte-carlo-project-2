import numpy as np
from src.gbm import gbm, A

def cmc_estimator(R, n, C, r, sigma2, S0, K, rng):
    payoffs = A(gbm(n, R, S0, r, sigma2, rng), K, r, C)
    se = np.std(payoffs, ddof=1) / np.sqrt(R)
    return np.mean(payoffs), se