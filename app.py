import joblib, pandas as pd, numpy as np, json, streamlit as st, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from scoring import pd_to_score, top_factors, loan_advice

st.set_page_config(page_title="SaakhScore", page_icon="🌾", layout="wide")
import subprocess

@st.cache_resource(show_spinner="Preparing model (first run only)...")
def load_art():
    path = "models/saakhscore.joblib"
    try:
        return joblib.load(path)
    except Exception:  # version mismatch or missing file -> retrain from synthetic data
        os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True); os.makedirs("data", exist_ok=True)
        subprocess.run([sys.executable, "src/train.py"], check=True)
        return joblib.load(path)

art = load_art()
model, explainer, FEATS, THR = art["model"], art["explainer"], art["features"], art["threshold"]
RAW = art["raw"]

st.title("🌾 SaakhScore — साख स्कोर")
st.caption("Credit score for gig & rural workers using everyday alternative data. Demo on SYNTHETIC data only.")
lang = st.radio("Language / भाषा", ["English", "हिन्दी"], horizontal=True)
H = lang == "हिन्दी"
tab1, tab2 = st.tabs(["Applicant view / आवेदक", "Lender view / ऋणदाता"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Age / उम्र", 19, 60, 32)
        income = st.number_input("Avg monthly income (₹) / मासिक आमदनी", 3000, 40000, 11000, 500)
        work = st.slider("Working days per month / काम के दिन", 5, 30, 20)
        vol = st.slider("Income ups & downs (0=steady, 1=very uneven) / आमदनी में उतार-चढ़ाव", 0.05, 0.9, 0.3)
    with c2:
        util = st.slider("Utility bills paid on time (0-1) / बिल समय पर", 0.0, 1.0, 0.75)
        rech = st.slider("Mobile recharge regularity (0-1) / रिचार्ज नियमित", 0.0, 1.0, 0.65)
        upi = st.slider("UPI inflow regularity (0-1) / UPI आमदनी नियमित", 0.0, 1.0, 0.55)
        shg = st.slider("SHG / savings months / बचत के महीने", 0, 24, 6)
    row = pd.DataFrame([dict(age=age, utility_on_time=util, recharge_regularity=rech, upi_inflow_regularity=upi,
                             shg_savings_months=shg, work_days_per_month=work, avg_monthly_income=income,
                             income_volatility=vol)])[FEATS]
    p = float(model.predict_proba(row)[:, 1][0]); score = pd_to_score(p)
    band, limit = loan_advice(score, income)
    m1, m2, m3 = st.columns(3)
    m1.metric("SaakhScore (300-900)", score)
    m2.metric("Risk band / जोखिम" , band)
    m3.metric("Suggested loan limit / सुझाया ऋण", f"₹{limit:,}")
    st.progress((score - 300) / 600)
    st.subheader("Why this score? / यह स्कोर क्यों?")
    for f in top_factors(explainer, row, 3):
        st.write(("✅ " if f["helps"] else "⚠️ ") + (f["hi"] if H else f["en"]))
    if score < 650:
        st.info("टिप: बिल समय पर भरें और हर महीने कुछ बचत करें — स्कोर बढ़ेगा।" if H else
                "Tip: pay bills on time and save a little every month to raise your score.")
    st.subheader("How to raise your score / स्कोर कैसे बढ़ाएँ" )
    levers = [
        ("Pay bills on time more often (+15%)", "बिल और समय पर भरें (+15%)", "utility_on_time", min(1.0, util + 0.15)),
        ("Recharge more regularly (+15%)", "रिचार्ज ज़्यादा नियमित करें (+15%)", "recharge_regularity", min(1.0, rech + 0.15)),
        ("Receive income via UPI more regularly (+15%)", "UPI से आमदनी और नियमित करें (+15%)", "upi_inflow_regularity", min(1.0, upi + 0.15)),
        ("Save 3 more months in SHG", "SHG में 3 महीने और बचत करें", "shg_savings_months", min(24, shg + 3)),
        ("Reduce income ups & downs (-0.1)", "आमदनी का उतार-चढ़ाव घटाएँ (-0.1)", "income_volatility", max(0.05, vol - 0.1)),
    ]
    gains = []
    for en, hi, feat, newv in levers:
        r2 = row.copy(); r2[feat] = newv
        sc2 = pd_to_score(float(model.predict_proba(r2)[:, 1][0]))
        gains.append((sc2 - score, hi if H else en, sc2))
    for d, label, sc2 in sorted(gains, reverse=True):
        st.write(f"➕ **{d:+d}** points → {sc2}  |  {label}")
    st.caption("This is advice support for a human lender, not an automatic decision. Synthetic demo.")

with tab2:
    st.subheader("Fairness report / निष्पक्षता रिपोर्ट")
    m = json.load(open("reports/metrics.json"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Model AUC", m["auc"]); c2.metric("Accuracy (before)", m["accuracy_before"])
    c3.metric("Accuracy (gender-mitigated)", m["accuracy_after_gender_mitigation"])
    rows = []
    for g in m["fairness_before"]:
        rows.append(dict(attribute=g,
            DP_diff_before=m["fairness_before"][g]["demographic_parity_diff"],
            DP_diff_after=m["fairness_after_gender_mitigated"][g]["demographic_parity_diff"],
            EO_diff_before=m["fairness_before"][g]["equalized_odds_diff"],
            EO_diff_after=m["fairness_after_gender_mitigated"][g]["equalized_odds_diff"]))
    st.dataframe(pd.DataFrame(rows))
    st.write("Decline rate by group (before → after gender mitigation)")
    for col in m["decline_rate_before"]:
        st.write(f"**{col}**", pd.DataFrame({"before": m["decline_rate_before"][col], "after": m["decline_rate_after"][col]}).T)
    st.subheader("What drives the model? / मॉडल किन बातों पर निर्भर है?")
    imp = pd.Series(RAW.booster_.feature_importance(importance_type="gain"), index=FEATS)
    st.bar_chart((imp / imp.sum()).sort_values())
    st.subheader("Bulk scoring (CSV upload) / एक साथ कई आवेदक")
    st.caption("Columns needed: " + ", ".join(FEATS))
    tmpl = pd.DataFrame([dict(age=30, utility_on_time=0.8, recharge_regularity=0.7, upi_inflow_regularity=0.6,
                              shg_savings_months=8, work_days_per_month=22, avg_monthly_income=12000, income_volatility=0.25)])
    st.download_button("Download CSV template", tmpl.to_csv(index=False), "template.csv", "text/csv")
    up = st.file_uploader("Upload applicants CSV", type="csv")
    if up is not None:
        try:
            d = pd.read_csv(up)
            missing = [c for c in FEATS if c not in d.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                pr = model.predict_proba(d[FEATS])[:, 1]
                d["saakh_score"] = [pd_to_score(x) for x in pr]
                d["risk_band"], d["suggested_limit_inr"] = zip(*[loan_advice(sc, inc) for sc, inc in zip(d["saakh_score"], d["avg_monthly_income"])])
                st.dataframe(d)
                st.download_button("Download scored CSV", d.to_csv(index=False), "scored.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not read file: {e}")
    st.warning("Mitigation was applied on gender only. Region/occupation gaps are reported honestly, not hidden. "
               "All data is synthetic; the model learns the generator's rules.")
