import json, joblib, numpy as np, pandas as pd, lightgbm as lgb, shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from fairlearn.metrics import (MetricFrame, demographic_parity_difference,
                               equalized_odds_difference, selection_rate)
from fairlearn.postprocessing import ThresholdOptimizer
from generate_data import generate

SEED = 42
FEATURES = ["age", "utility_on_time", "recharge_regularity", "upi_inflow_regularity",
            "shg_savings_months", "work_days_per_month", "avg_monthly_income", "income_volatility"]
SENSITIVE = ["gender", "region", "occupation"]
DECLINE_PD = 0.35  # decline if predicted default probability above this

df = generate(8000, SEED); df.to_csv("data/synthetic_applicants.csv", index=False)
X, y, S = df[FEATURES], df["default"], df[SENSITIVE]
Xtr, Xte, ytr, yte, Str, Ste = train_test_split(X, y, S, test_size=0.25, random_state=SEED, stratify=y)

mk = lambda: lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15, random_state=SEED, verbose=-1)
model = CalibratedClassifierCV(mk(), method="isotonic", cv=3).fit(Xtr, ytr)   # calibrated PD -> score
p = model.predict_proba(Xte)[:, 1]
auc = roc_auc_score(yte, p)
raw = mk().fit(Xtr, ytr)                                                        # for SHAP + mitigation
explainer = shap.TreeExplainer(raw)

def fair(pred):
    return {c: dict(demographic_parity_diff=round(float(demographic_parity_difference(yte, pred, sensitive_features=Ste[c])), 4),
                    equalized_odds_diff=round(float(equalized_odds_difference(yte, pred, sensitive_features=Ste[c])), 4))
            for c in SENSITIVE}
def rates(pred):
    return {c: MetricFrame(metrics=selection_rate, y_true=yte, y_pred=pred, sensitive_features=Ste[c]).by_group.round(3).to_dict()
            for c in SENSITIVE}

pred = (p > DECLINE_PD).astype(int)  # 1 = declined / high risk
to = ThresholdOptimizer(estimator=raw, constraints="demographic_parity", prefit=True, predict_method="predict_proba")
to.fit(Xtr, ytr, sensitive_features=Str["gender"])
pred_m = to.predict(Xte, sensitive_features=Ste["gender"], random_state=SEED)

metrics = dict(auc=round(auc, 4), decline_threshold_pd=DECLINE_PD,
               accuracy_before=round(float((pred == yte).mean()), 4),
               accuracy_after_gender_mitigation=round(float((pred_m == yte).mean()), 4),
               fairness_before=fair(pred), fairness_after_gender_mitigated=fair(pred_m),
               decline_rate_before=rates(pred), decline_rate_after=rates(pred_m))
json.dump(metrics, open("reports/metrics.json", "w"), indent=2, default=str)
joblib.dump(dict(model=model, raw=raw, explainer=explainer, features=FEATURES, threshold=DECLINE_PD),
            "models/saakhscore.joblib")
print(json.dumps(metrics, indent=1, default=str))
