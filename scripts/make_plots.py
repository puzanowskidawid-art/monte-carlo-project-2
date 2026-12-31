from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.gbm import Black_Scholes
from src.estimators import (
    cmc_estimator,
    stratified_estimator,
    antithetic_estimator,
    control_variate_estimator,
)

# the following functions were generated using AI and then modified and simplified manually

def plot_se_comparison(results_dir, S0, K, r, sigma2, R, m, rng):
    n = 5
    barriers = [np.inf, 200.0, 150.0, 120.0]
    barrier_labels = [r"$C = \infty$", "$C = 200$", "$C = 150$", "$C = 120$"]

    method_names = [
        "CMC",
        "Stratified (prop.)",
        "Stratified (opt.)",
        "Antithetic",
        "Control Variate",
    ]

    se_matrix = np.zeros((len(barriers), len(method_names)))

    for row_idx, C in enumerate(barriers):
        _, se_cmc = cmc_estimator(R, n, C, r, sigma2, S0, K, rng)
        _, se_sp = stratified_estimator(R, n, C, r, sigma2, S0, K, m, "proportional", rng)
        _, se_so = stratified_estimator(R, n, C, r, sigma2, S0, K, m, "optimal", rng)
        _, se_anti = antithetic_estimator(R, n, C, r, sigma2, S0, K, rng)
        _, se_cv = control_variate_estimator(R, n, C, r, sigma2, S0, K, rng)

        se_matrix[row_idx] = [se_cmc, se_sp, se_so, se_anti, se_cv]

    x = np.arange(len(barriers))
    width = 0.16

    fig, ax = plt.subplots(figsize=(9, 5))
    for col_idx, name in enumerate(method_names):
        offset = (col_idx - (len(method_names) - 1) / 2) * width
        ax.bar(x + offset, se_matrix[:, col_idx], width, label=name)

    ax.set_xlabel("Poziom bariery $C$")
    ax.set_ylabel("Błąd standardowy (SE)")
    ax.set_title(f"Porównanie błędu standardowego estymatorów ($n = {n}$, $R = {R:,}$)".replace(",", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(barrier_labels)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True)

    fig.tight_layout()
    out_path = results_dir / "se_comparison.pdf"
    fig.savefig(out_path)
    plt.close(fig)


def plot_price_vs_n(results_dir, S0, K, r, sigma2, R, rng):
    barriers = [200.0, 150.0, 120.0]
    n_values = [1, 2, 5, 10, 20, 50]

    bs_exact = Black_Scholes(S0, r, sigma2, K)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    for C in barriers:
        estimates = []
        for n in n_values:
            est, _ = control_variate_estimator(R, n, C, r, sigma2, S0, K, rng)
            estimates.append(est)
        ax.plot(
            n_values,
            estimates,
            marker="o",
            linewidth=1.8,
            label=f"$C = {int(C)}$",
        )

    ax.axhline(
        bs_exact,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label=rf"Black-Scholes ($C = \infty$): {bs_exact:.2f}",
    )

    ax.set_xlabel("Liczba kroków czasowych $n$")
    ax.set_ylabel(r"Szacowana cena opcji $\hat{I}_{n,C}$")
    ax.set_title(
        f"Wpływ częstotliwości monitorowania bariery ($n$) na cenę opcji ($R = {R:,}$)".replace(",", " ")
    )
    ax.set_xticks(n_values)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True)

    fig.tight_layout()
    out_path = results_dir / "price_vs_n.pdf"
    fig.savefig(out_path)
    plt.close(fig)


def plot_se_vs_m(results_dir, S0, K, r, sigma2, R, rng):
    n = 5
    barriers = [np.inf, 200.0, 150.0]
    barrier_labels = [r"$C = \infty$", "$C = 200$", "$C = 150$"]
    m_values = [2, 5, 10, 20, 50, 100]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    for C, label in zip(barriers, barrier_labels):
        se_opt = []
        for m in m_values:
            _, s_o = stratified_estimator(R, n, C, r, sigma2, S0, K, m, "optimal", rng)
            se_opt.append(s_o)
        ax.plot(m_values, se_opt, marker="o", linewidth=1.8, label=label)

    ax.set_xlabel("Liczba warstw $m$")
    ax.set_ylabel("Błąd standardowy (SE)")
    ax.set_title(
        f"Wpływ liczby warstw $m$ na błąd standardowy alokacji optymalnej ($n = {n}$, $R = {R:,}$)".replace(",", " ")
    )
    ax.set_xscale("log")
    ax.set_xticks(m_values)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True)

    fig.tight_layout()
    out_path = results_dir / "se_vs_m.pdf"
    fig.savefig(out_path)
    plt.close(fig)


def main():
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma2 = 0.125
    R = 100_000
    m = 20

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    rng = np.random.default_rng(123)

    plot_se_comparison(results_dir, S0, K, r, sigma2, R, m, rng)
    plot_price_vs_n(results_dir, S0, K, r, sigma2, R, rng)
    plot_se_vs_m(results_dir, S0, K, r, sigma2, R, rng)


if __name__ == "__main__":
    main()