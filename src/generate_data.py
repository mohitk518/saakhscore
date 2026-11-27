"""Synthetic data generator for SaakhScore.
NO real personal data is used. Everything is simulated with a fixed seed.
A latent 'repayment reliability' drives the alt-data features and default risk.
Mild historical bias is injected on purpose (to demonstrate fairness mitigation):
women and rural applicants have a slightly thinner digital footprint, and the
historical default labels carry a small extra penalty for them.
"""
import numpy as np, pandas as pd

def generate(n=8000, seed=42):
    rng = np.random.default_rng(seed)
    gender = rng.choice(["Female", "Male"], n, p=[0.45, 0.55])
    region = rng.choice(["Rural", "Semi-urban", "Urban"], n, p=[0.45, 0.30, 0.25])
    occupation = rng.choice(["Gig delivery", "Farm labour", "Street vendor", "Domestic work", "Artisan"],
                            n, p=[0.25, 0.25, 0.2, 0.15, 0.15])
    age = rng.integers(19, 60, n)
    reliability = rng.normal(0, 1, n)  # latent, unobserved

    f = (gender == "Female").astype(int); r = (region == "Rural").astype(int)
    gap = 0.9 * f + 0.9 * r

    utility_on_time = np.clip(0.72 + 0.12 * reliability - 0.05 * gap + rng.normal(0, 0.08, n), 0, 1)
    recharge_regularity = np.clip(0.65 + 0.12 * reliability - 0.06 * gap + rng.normal(0, 0.1, n), 0, 1)
    upi_inflow_regularity = np.clip(0.55 + 0.13 * reliability - 0.08 * gap + rng.normal(0, 0.12, n), 0, 1)
    shg_savings_months = np.clip(np.round(6 + 3 * reliability + 2 * f + rng.normal(0, 2.5, n)), 0, 24)
    work_days_per_month = np.clip(np.round(19 + 2.5 * reliability + rng.normal(0, 3, n)), 5, 30)
    avg_monthly_income = np.clip(9000 + 2500 * reliability + rng.normal(0, 2500, n)
                                 + np.where(occupation == "Gig delivery", 2500, 0)
                                 - np.where(occupation == "Farm labour", 1500, 0), 3000, 40000).round(-2)
    income_volatility = np.clip(0.35 - 0.06 * reliability + rng.normal(0, 0.07, n), 0.05, 0.9)

    logit = -1.5 - 1.9 * reliability + 0.55 * r + 0.55 * f  # extra term = injected historical bias
    default = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    return pd.DataFrame(dict(
        age=age, gender=gender, region=region, occupation=occupation,
        utility_on_time=utility_on_time.round(3), recharge_regularity=recharge_regularity.round(3),
        upi_inflow_regularity=upi_inflow_regularity.round(3), shg_savings_months=shg_savings_months,
        work_days_per_month=work_days_per_month, avg_monthly_income=avg_monthly_income,
        income_volatility=income_volatility.round(3), default=default))

if __name__ == "__main__":
    df = generate(); df.to_csv("data/synthetic_applicants.csv", index=False)
    print(df.shape, "default rate:", df.default.mean().round(3))
