import numpy as np, pandas as pd

def pd_to_score(p):
    """Default probability -> 300..900 score (higher = safer). 600 pts at 3:1 good:bad odds, 50 pts per doubling."""
    p = float(np.clip(p, 0.001, 0.999))
    return int(np.clip(round(600 + 50 * np.log2(((1 - p) / p) / 3)), 300, 900))

# Plain-word reasons: feature -> (English good, English bad, Hindi good, Hindi bad)
REASONS = {
    "utility_on_time": ("Pays utility bills on time", "Utility bills often paid late",
                        "बिजली/पानी का बिल समय पर भरते हैं", "बिल अक्सर देर से भरे जाते हैं"),
    "recharge_regularity": ("Regular mobile recharges", "Irregular mobile recharges",
                            "मोबाइल रिचार्ज नियमित है", "मोबाइल रिचार्ज अनियमित है"),
    "upi_inflow_regularity": ("Steady UPI income inflow", "Uneven UPI income inflow",
                              "UPI से आमदनी नियमित आती है", "UPI से आमदनी अनियमित है"),
    "shg_savings_months": ("Long SHG/savings habit", "Short savings history",
                           "SHG/बचत की अच्छी आदत", "बचत का इतिहास कम है"),
    "work_days_per_month": ("Works many days a month", "Few working days a month",
                            "महीने में काम के दिन ज़्यादा हैं", "महीने में काम के दिन कम हैं"),
    "avg_monthly_income": ("Good monthly income", "Low monthly income",
                           "मासिक आमदनी अच्छी है", "मासिक आमदनी कम है"),
    "income_volatility": ("Stable income", "Income goes up and down a lot",
                          "आमदनी स्थिर है", "आमदनी में बहुत उतार-चढ़ाव है"),
    "age": ("Age profile supports repayment", "Age profile adds some risk",
            "उम्र का प्रोफ़ाइल चुकौती के अनुकूल है", "उम्र का प्रोफ़ाइल थोड़ा जोखिम बढ़ाता है"),
}

def top_factors(explainer, row_df, k=3):
    sv = explainer.shap_values(row_df)
    sv = sv[1] if isinstance(sv, list) else sv
    sv = np.array(sv).reshape(-1)
    order = np.argsort(-np.abs(sv))[:k]
    out = []
    for i in order:
        f = row_df.columns[i]; good = sv[i] < 0  # negative SHAP on default prob = lowers risk
        en = REASONS[f][0 if good else 1]; hi = REASONS[f][2 if good else 3]
        out.append(dict(feature=f, helps=bool(good), impact=float(abs(sv[i])), en=en, hi=hi))
    return out

def loan_advice(score, income):
    """Simple policy: loan limit = multiple of monthly income by score band."""
    if score >= 750: band, mult = "Low risk", 4.0
    elif score >= 650: band, mult = "Moderate risk", 2.5
    elif score >= 550: band, mult = "Higher risk", 1.0
    else: band, mult = "High risk", 0.0
    return band, int(round(income * mult, -2))
