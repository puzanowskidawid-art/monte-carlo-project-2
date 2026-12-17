from src.estimators import cmc_estimator
from src.gbm import Black_Scholes
import numpy as np

r = 0.05
sigma2 = 0.125
S0 = 100
K = 100
seed = 67
R = 1000000
n = 1
C = np.inf
C = 200

print(cmc_estimator(R, n, C, r, sigma2, S0, K, np.random.default_rng(seed)))
print(Black_Scholes(S0, r, sigma2, K))