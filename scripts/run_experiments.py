from src.estimators import cmc_estimator, stratified_estimator, antithetic_estimator, control_variate_estimator
from src.gbm import Black_Scholes
import numpy as np

r = 0.05
sigma2 = 0.125
S0 = 100
K = 100
seed = 2137
R = 1000000
n = 1
C = np.inf
m = 10

print(Black_Scholes(S0, r, sigma2, K))
print(cmc_estimator(R, n, C, r, sigma2, S0, K, np.random.default_rng(seed)))
print(stratified_estimator(R, n, C, r, sigma2, S0, K, m, "proportional", np.random.default_rng(seed)))
print(stratified_estimator(R, n, C, r, sigma2, S0, K, m, "optimal", np.random.default_rng(seed)))
print(antithetic_estimator(R, n, C, r, sigma2, S0, K, np.random.default_rng(seed)))
print(control_variate_estimator(R, n, C, r, sigma2, S0, K, np.random.default_rng(seed)))