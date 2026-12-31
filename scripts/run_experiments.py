from pathlib import Path
import numpy as np
import pandas as pd

from src.gbm import Black_Scholes
from src.estimators import (
    cmc_estimator,
    stratified_estimator,
    antithetic_estimator,
    control_variate_estimator,
)

# the following function was generated using AI and then modified and simplified manually

def main():
    # Parametry problemu
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma2 = 0.125
    R = 100_000
    m = 20

    scenarios = [
        (1, np.inf),
        (5, 200.0),
        (5, 150.0),
    ]

    bs_exact = Black_Scholes(S0, r, sigma2, K)

    rng = np.random.default_rng(42)
    rows = []

    for n, C in scenarios:
        # 1. CMC (punkt odniesienia do VRF)
        est_cmc, se_cmc = cmc_estimator(R, n, C, r, sigma2, S0, K, rng)

        methods = [
            ("CMC", est_cmc, se_cmc),
            ("Stratified (prop.)", *stratified_estimator(R, n, C, r, sigma2, S0, K, m, "proportional", rng)),
            ("Stratified (opt.)", *stratified_estimator(R, n, C, r, sigma2, S0, K, m, "optimal", rng)),
            ("Antithetic", *antithetic_estimator(R, n, C, r, sigma2, S0, K, rng)),
            ("Control Variate", *control_variate_estimator(R, n, C, r, sigma2, S0, K, rng)),
        ]

        c_label = r"\infty" if np.isinf(C) else f"{int(C)}"

        for name, est, se in methods:
            ci_low = est - 1.96 * se
            ci_high = est + 1.96 * se
            vrf = (se_cmc / se) ** 2 if se > 1e-12 else np.inf

            rows.append({
                "n": n,
                "C": "inf" if np.isinf(C) else int(C),
                "C_tex": f"${c_label}$",
                "Metoda": name,
                "Estymator": est,
                "SE": se,
                "CI_95": f"[{ci_low:.4f}, {ci_high:.4f}]",
                "VRF": "inf" if np.isinf(vrf) else round(vrf, 2),
                "VRF_tex": r"$\infty$" if np.isinf(vrf) else f"{vrf:.2f}",
            })

    df = pd.DataFrame(rows)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    csv_cols = ["n", "C", "Metoda", "Estymator", "SE", "CI_95", "VRF"]
    df[csv_cols].to_csv(results_dir / "summary_table.csv", index=False)

    df_tex = df[["n", "C_tex", "Metoda", "Estymator", "SE", "CI_95", "VRF_tex"]].copy()
    df_tex.columns = ["$n$", "$C$", "Metoda", r"$\hat{I}$", "SE", "95\\% PU", "VRF"]

    latex_code = df_tex.to_latex(
        index=False,
        escape=False,
        float_format="%.4f",
        position="H",
        caption="Porównanie estymatorów Monte Carlo dla wybranych wartości $n$ i $C$ ($R = 100\\,000$, $m = 20$).",
        label="tab:wyniki",
    )
    (results_dir / "summary_table.tex").write_text(latex_code, encoding="utf-8")

    print(df[csv_cols].to_string(index=False))


if __name__ == "__main__":
    main()