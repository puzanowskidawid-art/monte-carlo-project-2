# Pricing Up-and-Out Barrier Options with Monte Carlo Simulation

Implementation of Monte Carlo estimators with variance reduction techniques (Crude Monte Carlo, stratified sampling with proportional and optimal allocation, antithetic variates, and control variates) for pricing a discretized *up-and-out* barrier call option.

## Repository Structure
- `src/` – implementation of the Black-Scholes formula and Monte Carlo estimators
- `scripts/run_experiments.py` – script generating the main LaTeX summary table (`results/summary_table.tex`)
- `scripts/make_plots.py` – script generating report figures (`results/*.pdf`)
- `results/` – generated tables and plots